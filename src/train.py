import warnings
warnings.warn(
    "trainer.py está deprecado. Use main.py com NRMSLightning.",
    DeprecationWarning,
    stacklevel=2,
)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import wandb
from src.evaluate import compute_auc, compute_ndcg


def train(model, train_dataset, dev_dataset, config, device):

    wandb.init(
        project="mind-news-rec",
        config={
            "model":         "NRMSPlus",
            "embedding_dim": config.embedding_dim,
            "num_heads":     config.num_heads,
            "neg_samples":   config.neg_samples,
            "learning_rate": config.learning_rate,
            "epochs":        config.epochs,
        }
    )

    train_loader = DataLoader(
        train_dataset, batch_size=config.batch_size,
        shuffle=True, num_workers=4, pin_memory=True
    )
    dev_loader = DataLoader(
        dev_dataset, batch_size=config.batch_size,
        shuffle=False, num_workers=4
    )

    optimizer = AdamW(model.parameters(), lr=config.learning_rate, weight_decay=1e-2)
    scheduler = CosineAnnealingLR(optimizer, T_max=config.epochs)
    criterion = nn.CrossEntropyLoss()

    best_auc = 0.0

    for epoch in range(config.epochs):
        model.train()
        total_loss = 0.0

        for step, batch in enumerate(train_loader):
            optimizer.zero_grad()

            logits = model(batch, device)
            labels = batch["label"].to(device)
            loss   = criterion(logits, labels)

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()

            if step % 100 == 0:
                wandb.log({
                    "train/loss": loss.item(),
                    "train/step": epoch * len(train_loader) + step
                })

        scheduler.step()

        auc, ndcg5, ndcg10 = evaluate(model, dev_loader, device)

        wandb.log({
            "val/auc":    auc,
            "val/ndcg5":  ndcg5,
            "val/ndcg10": ndcg10,
            "epoch":      epoch
        })

        print(f"Epoch {epoch+1} | Loss: {total_loss/len(train_loader):.4f} "
              f"| AUC: {auc:.4f} | nDCG@5: {ndcg5:.4f}")

        if auc > best_auc:
            best_auc = auc
            torch.save(model.state_dict(), "checkpoints/best_model.pt")

    wandb.finish()


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_labels, all_scores = [], []

    for batch in loader:
        scores = model(batch, device)
        all_scores.extend(scores.cpu().tolist())
        all_labels.extend(batch["label"].tolist())

    auc    = compute_auc(all_labels, all_scores)
    ndcg5  = compute_ndcg(all_labels, all_scores, k=5)
    ndcg10 = compute_ndcg(all_labels, all_scores, k=10)

    return auc, ndcg5, ndcg10