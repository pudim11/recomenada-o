import torch
import torch.nn as nn
import torch.nn.functional as F
import math



class ShortTermEncoder(nn.Module):


    def __init__(self, config):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=config.embedding_dim,
            num_heads=config.num_heads,
            dropout=config.dropout,
            batch_first=True    
        )
        self.norm    = nn.LayerNorm(config.embedding_dim)
        self.dropout = nn.Dropout(config.dropout)


        self.query_vec = nn.Parameter(torch.randn(config.embedding_dim))

    def forward(self, history_emb: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:


        pad_mask = ~mask  

        out, _ = self.attn(
            query=history_emb,
            key=history_emb,
            value=history_emb,
            key_padding_mask=pad_mask
        )
        out = self.norm(history_emb + self.dropout(out))  # residual

        scores = torch.matmul(out, self.query_vec)   
        min_val = torch.finfo(scores.dtype).min      
        scores = scores.masked_fill(pad_mask, min_val)
        weights = F.softmax(scores, dim=-1)          

        return torch.bmm(weights.unsqueeze(1), out).squeeze(1)  


class CrossAttentionRefinement(nn.Module):

    def __init__(self, config):
        super().__init__()
        dim = config.embedding_dim

        self.W_q = nn.Linear(dim, dim)   
        self.W_v = nn.Linear(dim, dim)  
        self.scale = math.sqrt(dim)
        self.norm  = nn.LayerNorm(dim)

    def forward(
        self,
        candidate_emb: torch.Tensor,    
        history_emb: torch.Tensor,     
        mask: torch.Tensor              
    ) -> torch.Tensor:
        """Retorna user embedding contextualizado: [batch, dim]"""

        q = self.W_q(candidate_emb).unsqueeze(1)    
        k = self.W_k(history_emb)                   
        v = self.W_v(history_emb)                   

        scores = torch.bmm(q, k.transpose(1, 2)) / self.scale  

        pad_mask = (~mask).unsqueeze(1)   
        min_val = torch.finfo(scores.dtype).min
        scores = scores.masked_fill(pad_mask, min_val)

        weights = F.softmax(scores, dim=-1)           
        context = torch.bmm(weights, v).squeeze(1)    

        return self.norm(context)


class LongShortTermFusion(nn.Module):

    def __init__(self, config):
        super().__init__()
        # long-term: embedding de ID do usuário
        # será inicializado depois que soubermos num_users
        self.long_term_emb = None
        self.user_id_dim   = config.user_id_dim
        self.embedding_dim = config.embedding_dim

        # projeta user_id_dim → embedding_dim para poder combinar
        self.long_proj = nn.Linear(config.user_id_dim, config.embedding_dim)

        # gate: decide quanto de long vs short usar
        # recebe a concatenação dos dois e gera um peso em [0,1]
        self.gate = nn.Sequential(
            nn.Linear(config.embedding_dim * 2, config.embedding_dim),
            nn.Sigmoid()
        )

    def init_user_embeddings(self, num_users: int):
        self.long_term_emb = nn.Embedding(num_users, self.user_id_dim)

    def forward(self, user_idx: torch.Tensor, short_term: torch.Tensor) -> torch.Tensor:
        """
        user_idx:   [batch]
        short_term: [batch, embedding_dim]

        Retorna: [batch, embedding_dim]
        """
        long_raw  = self.long_term_emb(user_idx)        # [batch, user_id_dim]
        long_term = self.long_proj(long_raw)             # [batch, embedding_dim]

        # gate decide a mistura
        gate_input  = torch.cat([long_term, short_term], dim=-1)
        gate_weight = self.gate(gate_input)              # [batch, embedding_dim]

        return gate_weight * long_term + (1 - gate_weight) * short_term
    def forward(self, user_idx, short_term):
        known = user_idx >= 0
        long_raw = torch.zeros(
            user_idx.size(0), self.user_id_dim, device=user_idx.device
        )
        if known.any():
            long_raw[known] = self.long_term_emb(user_idx[known])

        long_term   = self.long_proj(long_raw)
        gate_input  = torch.cat([long_term, short_term], dim=-1)
        gate_weight = self.gate(gate_input)

        return gate_weight * long_term + (1 - gate_weight) * short_term