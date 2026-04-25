from collections import defaultdict
import pytorch_lightning as pl
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from src.evaluate import compute_auc, compute_ndcg_grouped, compute_mrr


class NRMSLightning(pl.LightningModule):

    def __init__(self, model, config):
        super().__init__()
        self.model     = model
        self.config    = config
        self.criterion = nn.CrossEntropyLoss()
        self._val_outputs = []

    def forward(self, batch):
        return self.model(batch, self.device)

    # ── Treino ───────────────────────────────────────────────────────

    def training_step(self, batch, batch_idx):
        logits = self(batch)
        labels = batch["label"].to(self.device)
        loss   = self.criterion(logits, labels)
        self.log("train/loss", loss, prog_bar=True, on_step=True)
        return loss

    # ── Validação ────────────────────────────────────────────────────

    def validation_step(self, batch, batch_idx):
        scores = self(batch)
        labels = batch["label"].to(self.device)
        self._val_outputs.append({
            "scores":  scores.detach().cpu(),
            "labels":  labels.detach().cpu(),
            "imp_ids": batch["imp_id"],        # lista de strings do batch
        })

    def on_validation_epoch_end(self):
        all_scores  = torch.cat([x["scores"] for x in self._val_outputs]).numpy()
        all_labels  = torch.cat([x["labels"] for x in self._val_outputs]).numpy()
        all_imp_ids = [iid for x in self._val_outputs for iid in x["imp_ids"]]

        # agrupa por impressão para nDCG e MRR corretos
        groups = defaultdict(lambda: {"labels": [], "scores": []})
        for iid, lbl, sc in zip(all_imp_ids, all_labels, all_scores):
            groups[iid]["labels"].append(int(lbl))
            groups[iid]["scores"].append(float(sc))

        grouped_labels = [g["labels"] for g in groups.values()]
        grouped_scores = [g["scores"] for g in groups.values()]

        auc    = compute_auc(all_labels, all_scores)
        ndcg5  = compute_ndcg_grouped(grouped_labels, grouped_scores, k=5)
        ndcg10 = compute_ndcg_grouped(grouped_labels, grouped_scores, k=10)
        mrr    = compute_mrr(grouped_labels, grouped_scores)

        self.log("val/auc",    auc,    prog_bar=True)
        self.log("val/ndcg5",  ndcg5,  prog_bar=True)
        self.log("val/ndcg10", ndcg10, prog_bar=False)
        self.log("val/mrr",    mrr,    prog_bar=False)

        self._val_outputs.clear()

    # ── Otimizador ───────────────────────────────────────────────────

    def configure_optimizers(self):
        optimizer = AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=1e-2
        )
        scheduler = CosineAnnealingLR(optimizer, T_max=self.config.epochs)
        return [optimizer], [{"scheduler": scheduler, "interval": "epoch"}]