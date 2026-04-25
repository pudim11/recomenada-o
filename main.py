import os
import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from config import load_config
from src.dataset import MINDDataset
from src.news_encoder import NewsEncoder
from src.model import NRMSPlus
from src.lightning_model import NRMSLightning


def main():
    config    = load_config("config.yaml")
    tokenizer = AutoTokenizer.from_pretrained(config.bert_model_name)

    train_dataset = MINDDataset(config.train_dir, config, tokenizer, is_train=True)
    dev_dataset   = MINDDataset(config.dev_dir,   config, tokenizer, is_train=False)

    train_loader = DataLoader(
        train_dataset, batch_size=config.batch_size,
        shuffle=True,  num_workers=4, persistent_workers=True
    )
    dev_loader = DataLoader(
        dev_dataset,   batch_size=config.batch_size,
        shuffle=False, num_workers=4, persistent_workers=True
    )

    news_encoder = NewsEncoder(config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    news_encoder.build_cache(train_dataset.news, tokenizer, device=device)
    base_model = NRMSPlus(config, news_encoder)
    base_model.init_users(train_dataset.num_users)

    lit_model    = NRMSLightning(base_model, config)
    wandb_logger = WandbLogger(project="mind-news-rec")

    checkpoint_callback = ModelCheckpoint(
        dirpath="checkpoints/",
        filename="nrms-{epoch:02d}-auc{val/auc:.4f}",
        save_last=True,
        save_top_k=1,
        monitor="val/auc",      # corrigido: monitoramos AUC, não loss
        mode="max",             # AUC maior = melhor (ao contrário de loss)
    )

    trainer = pl.Trainer(
        max_epochs=config.epochs,
        logger=wandb_logger,
        callbacks=[checkpoint_callback],
        accelerator="auto",
        devices=1,
        precision="16-mixed",
        limit_train_batches=0.2,
        limit_val_batches=0.05,
        val_check_interval=0.1,
    )

    print("\n── Iniciando ou Retomando o treino ──")
    if os.path.exists("checkpoints/last.ckpt"):
        print("Checkpoint encontrado! Retomando o treinamento...")
        trainer.fit(lit_model, train_loader, dev_loader, ckpt_path="checkpoints/last.ckpt")
    else:
        print("Nenhum checkpoint encontrado. Começando do zero...")
        trainer.fit(lit_model, train_loader, dev_loader)


if __name__ == "__main__":
    main()