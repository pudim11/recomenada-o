import random
import torch
from torch.utils.data import Dataset
from datasets import load_dataset
from transformers import AutoTokenizer
from typing import List, Tuple


class MINDDataset(Dataset):
    def __init__(self, data_dir: str, config, tokenizer: AutoTokenizer, is_train: bool):
        self.config    = config
        self.tokenizer = tokenizer
        self.is_train  = is_train

        self.news, self.news_index = self._load_news(data_dir)
        self.user_index, self.num_users, self.samples = self._load_behaviors(data_dir)

    def _load_news(self, data_dir):
        ds = load_dataset(
            "csv",
            data_files=f"{data_dir}/news.tsv",
            delimiter="\t",
            column_names=[
                "news_id", "category", "subcategory",
                "title", "abstract", "url",
                "title_ent", "abstract_ent"
            ],
            split="train"
        )
        news_index = {row["news_id"]: i for i, row in enumerate(ds)}
        return ds, news_index

    def _load_behaviors(self, data_dir):
        ds = load_dataset(
            "csv",
            data_files=f"{data_dir}/behaviors.tsv",
            delimiter="\t",
            column_names=["imp_id", "user_id", "time", "history", "impressions"],
            split="train"
        )

        unique_users = list({row["user_id"] for row in ds})
        user_index   = {uid: i for i, uid in enumerate(unique_users)}
        num_users    = len(unique_users)

        samples = []
        for row in ds:
            user_idx = user_index.get(row["user_id"], -1)
            history  = row["history"].split() if row["history"] else []

            impressions = [
                (item.split("-")[0], int(item.split("-")[1]))
                for item in row["impressions"].split()
            ]

            if self.is_train:
                positives = [nid for nid, lbl in impressions if lbl == 1]
                negatives = [nid for nid, lbl in impressions if lbl == 0]

                for pos in positives:
                    negs = random.choices(
                        negatives if negatives else [pos],
                        k=self.config.neg_samples
                    )
                    samples.append({
                        "user_idx":  user_idx,
                        "history":   history,
                        "candidate": pos,
                        "negatives": negs,
                    })
            else:
                for nid, lbl in impressions:
                    samples.append({
                        "user_idx":  user_idx,
                        "history":   history,
                        "candidate": nid,
                        "label":     lbl,
                        "imp_id":    str(row["imp_id"]),
                    })

        return user_index, num_users, samples

    def _tokenize(self, news_id: str) -> torch.Tensor:
        if news_id not in self.news_index:
            return torch.zeros(self.config.max_title_len, dtype=torch.long)

        title = self.news[self.news_index[news_id]]["title"] or ""
        enc   = self.tokenizer(
            title,
            max_length=self.config.max_title_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        return enc["input_ids"].squeeze(0)

    def _encode_history(
        self, history: List[str]
    ) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
        """
        Retorna:
          tokens    : [max_history, title_len]
          mask      : [max_history]  True = posição real
          ids       : lista de news_ids com padding por string vazia

        O terceiro elemento (ids) é a correção principal:
        agora o modelo pode buscar os embeddings corretos no cache
        do NewsEncoder em vez de usar um fallback linear.
        """
        max_h   = self.config.max_history
        history = history[-max_h:]
        num_real = len(history)

        encoded = [self._tokenize(nid) for nid in history]
        pad     = torch.zeros(self.config.max_title_len, dtype=torch.long)
        while len(encoded) < max_h:
            encoded.append(pad)

        # IDs também precisam de padding para manter comprimento fixo
        history_ids = history + [""] * (max_h - num_real)

        tokens = torch.stack(encoded)
        mask   = torch.zeros(max_h, dtype=torch.bool)
        mask[:num_real] = True

        return tokens, mask, history_ids

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        hist_tokens, hist_mask, hist_ids = self._encode_history(s["history"])

        if self.is_train:
            cand_ids = [s["candidate"]] + s["negatives"]   # lista de 1+K strings

            cand   = self._tokenize(s["candidate"]).unsqueeze(0)
            negs   = torch.stack([self._tokenize(n) for n in s["negatives"]])
            group  = torch.cat([cand, negs], dim=0)         # [1+K, title_len]

            return {
                "candidate":    self._tokenize(s["candidate"]),
                "candidate_id": s["candidate"],
                "history":      hist_tokens,
                "history_ids":  hist_ids,
                "history_mask": hist_mask,
                "user_idx":     torch.tensor(s["user_idx"], dtype=torch.long),
                "label":        torch.tensor(s["label"], dtype=torch.float),
                "imp_id":       s["imp_id"],               # ← linha nova
            }
        else:
            return {
                "candidate":    self._tokenize(s["candidate"]),
                "candidate_id": s["candidate"],      # string única
                "history":      hist_tokens,
                "history_ids":  hist_ids,
                "history_mask": hist_mask,
                "user_idx":     torch.tensor(s["user_idx"], dtype=torch.long),
                "label":        torch.tensor(s["label"], dtype=torch.float),
            }