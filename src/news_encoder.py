import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer
from tqdm import tqdm
import os


class NewsEncoder(nn.Module):
    """
    Usa DistilBERT para gerar embeddings de notícias.
    
    No primeiro uso, processa todas as notícias e salva em disco.
    Nos usos seguintes, carrega direto do cache — muito mais rápido.
    
    A projeção linear no final converte os 768 dims do BERT
    para o embedding_dim que o restante do modelo usa.
    """

    def __init__(self, config):
        super().__init__()
        self.config = config

        self.bert = AutoModel.from_pretrained(config.bert_model_name)

        # projeta 768 → embedding_dim
        # o BERT foi treinado com 768, mas nosso modelo usa embedding_dim
        self.projection = nn.Sequential(
            nn.Linear(config.bert_output_dim, config.embedding_dim),
            nn.LayerNorm(config.embedding_dim),
            nn.Dropout(config.dropout),
        )

        self._cache = None  # preenchido pelo build_cache()

    @torch.no_grad()
    def build_cache(self, news_dataset, tokenizer, device):
        """
        Pré-computa embeddings de todas as notícias e salva em disco.
        Só precisa rodar uma vez.
        """
        if os.path.exists(self.config.cache_path):
            print("Cache encontrado, carregando...")
            self._cache = torch.load(self.config.cache_path, map_location=device, weights_only=True)
            return

        print("Construindo cache de embeddings...")
        self.bert.to(device).eval()

        all_embeddings = {}

        for news in tqdm(news_dataset):
            nid   = news["news_id"]
            title = news["title"] or ""

            tokens = tokenizer(
                title,
                max_length=self.config.max_title_len,
                padding="max_length",
                truncation=True,
                return_tensors="pt"
            ).to(device)

            output = self.bert(**tokens)
            # token [CLS] como representação da sentença — padrão BERT
            cls_emb = output.last_hidden_state[:, 0, :]  # [1, 768]

            all_embeddings[nid] = cls_emb.squeeze(0).cpu()

        torch.save(all_embeddings, self.config.cache_path)
        self._cache = all_embeddings
        print(f"Cache salvo em {self.config.cache_path}")

    def forward(self, news_ids: list, device) -> torch.Tensor:
        """
        Dado uma lista de news_ids, retorna tensor [N, embedding_dim].
        Busca no cache e aplica a projeção linear.
        """
        # pad precisa estar no mesmo device que os tensores do cache
        # (cache pode estar na GPU se build_cache foi chamado com device="cuda")
        pad = torch.zeros(self.config.bert_output_dim, device=device)
        raw = torch.stack([
            self._cache.get(nid, pad).to(device) for nid in news_ids
        ])

        return self.projection(raw)          # [N, embedding_dim]