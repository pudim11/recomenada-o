import torch
import torch.nn as nn
import torch.nn.functional as F
from src.user_encoder import ShortTermEncoder, CrossAttentionRefinement, LongShortTermFusion


class FreshnessScorer(nn.Module):


    def __init__(self, decay_rate: float = 0.1):
        super().__init__()
        self.decay_rate = decay_rate

    def forward(self, hours_since_publish: torch.Tensor) -> torch.Tensor:
        return torch.exp(-self.decay_rate * hours_since_publish)


class NRMSPlus(nn.Module):
    """
    NRMS com DistilBERT, long/short-term encoder,
    cross-attention candidata→histórico e freshness decay.
    """

    def __init__(self, config, news_encoder):
        super().__init__()
        self.config       = config
        self.news_encoder = news_encoder
        self.short_term   = ShortTermEncoder(config)
        self.cross_attn   = CrossAttentionRefinement(config)
        self.fusion       = LongShortTermFusion(config)
        self.freshness    = FreshnessScorer(decay_rate=0.1)
        self.freshness_weight = nn.Parameter(torch.tensor(0.3))

    def init_users(self, num_users: int):
        self.fusion.init_user_embeddings(num_users)

    # ── Helpers ───────────────────────────────────────────────────────

    def _lookup(self, ids_flat: list, device) -> torch.Tensor:
        """Busca embeddings no cache para uma lista flat de news_ids."""
        return self.news_encoder(ids_flat, device)   # [N, embedding_dim]

    def _collated_ids_to_emb(self, collated_ids, device, dim0, dim1):
        """
        O DataLoader transpõe listas de listas ao montar o batch.

        Se cada amostra retorna:   [dim1 strings]  (ex: 5 candidatas)
        Após collate de dim0 amostras: [dim1 listas de dim0 strings]
                                        ↑ transposto: dim1 virou o eixo externo!

        Esta função corrige isso:
          1. Achata [dim1, dim0] → lista flat com dim1*dim0 ids
          2. Busca embeddings → [dim1*dim0, emb_dim]
          3. view(dim1, dim0, d) → transpõe → [dim0, dim1, d]

        Retorna: [dim0, dim1, embedding_dim]  (batch-first, correto)
        """
        flat = [nid for group in collated_ids for nid in group]
        emb  = self._lookup(flat, device)                             # [dim1*dim0, d]
        return (
            emb
            .view(dim1, dim0, self.config.embedding_dim)              # [dim1, dim0, d]
            .transpose(0, 1)                                          # [dim0, dim1, d]
            .contiguous()
        )

    # ── Forward ───────────────────────────────────────────────────────

    def forward(self, batch: dict, device) -> torch.Tensor:
        """
        Modo treino  : retorna logits [B, 1+neg_samples]
        Modo validação: retorna score [B]
        """
        history_mask = batch["history_mask"].to(device)
        user_idx     = batch["user_idx"].to(device)
        B            = user_idx.size(0)
        max_h        = self.config.max_history

        # ── 1. Histórico via cache ────────────────────────────────────
        # Após collate, batch["history_ids"] tem shape [max_h, B]
        hist_emb = self._collated_ids_to_emb(
            batch["history_ids"], device, dim0=B, dim1=max_h
        )
        # [B, max_h, embedding_dim]

        # ── 2. Short-term interest ────────────────────────────────────
        short_term = self.short_term(hist_emb, history_mask)          # [B, dim]

        if "candidates_ids" in batch:
            # ── Modo treino ───────────────────────────────────────────
            # Após collate, batch["candidates_ids"] tem shape [1+K, B]
            # len(batch["candidates_ids"]) dá 1+K corretamente
            num_cands = len(batch["candidates_ids"])
            cand_emb  = self._collated_ids_to_emb(
                batch["candidates_ids"], device, dim0=B, dim1=num_cands
            )
            # [B, 1+K, dim]

            pos_emb    = cand_emb[:, 0, :]                            # [B, dim]
            user_ctx   = self.cross_attn(pos_emb, hist_emb, history_mask)
            user_final = self.fusion(user_idx, user_ctx)              # [B, dim]

            scores = torch.bmm(
                cand_emb,                                             # [B, 1+K, dim]
                user_final.unsqueeze(-1)                              # [B, dim, 1]
            ).squeeze(-1)                                             # [B, 1+K]

            return scores

        else:
            # ── Modo validação ────────────────────────────────────────
            # candidate_id é lista simples de B strings — sem transposição
            cand_emb   = self._lookup(batch["candidate_id"], device)  # [B, dim]

            user_ctx   = self.cross_attn(cand_emb, hist_emb, history_mask)
            user_final = self.fusion(user_idx, user_ctx)

            score = (cand_emb * user_final).sum(dim=-1)               # [B]

            if "hours_since_publish" in batch:
                hours     = batch["hours_since_publish"].to(device).float()
                freshness = self.freshness(hours)
                score     = score + self.freshness_weight * freshness

            return score