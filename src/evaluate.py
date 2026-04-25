import numpy as np
from sklearn.metrics import roc_auc_score
from typing import List


def compute_auc(labels: List[float], scores: List[float]) -> float:
    return roc_auc_score(labels, scores)


def compute_mrr(
    grouped_labels: List[List[int]],
    grouped_scores: List[List[float]]
) -> float:

    rrs = []
    for labels, scores in zip(grouped_labels, grouped_scores):
        pairs = sorted(zip(scores, labels), key=lambda x: -x[0])
        for rank, (_, lbl) in enumerate(pairs, start=1):
            if lbl == 1:
                rrs.append(1.0 / rank)
                break
        else:
            rrs.append(0.0)
    return float(np.mean(rrs))


def compute_ndcg_grouped(
    grouped_labels: List[List[int]],
    grouped_scores: List[List[float]],
    k: int
) -> float:
    
    ndcgs = []
    for labels, scores in zip(grouped_labels, grouped_scores):
        pairs = sorted(zip(scores, labels), key=lambda x: -x[0])
        top_k = pairs[:k]
        dcg   = sum(lbl / np.log2(i + 2) for i, (_, lbl) in enumerate(top_k))
        ideal = sorted([lbl for _, lbl in pairs], reverse=True)[:k]
        idcg  = sum(lbl / np.log2(i + 2) for i, lbl in enumerate(ideal))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)
    return float(np.mean(ndcgs))