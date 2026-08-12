"""
ranking_metrics.py
Precision@K, Recall@K, NDCG@K implemented from scratch.
"""
import numpy as np


def precision_at_k(recommended_items: list, relevant_items: set, k: int) -> float:
    top_k = recommended_items[:k]
    hits = sum(1 for item in top_k if item in relevant_items)
    return hits / k


def recall_at_k(recommended_items: list, relevant_items: set, k: int) -> float:
    if len(relevant_items) == 0:
        return 0.0
    top_k = recommended_items[:k]
    hits = sum(1 for item in top_k if item in relevant_items)
    return hits / len(relevant_items)


def dcg_at_k(recommended_items: list, relevant_items: set, k: int) -> float:
    dcg = 0.0
    for i, item in enumerate(recommended_items[:k]):
        relevance = 1.0 if item in relevant_items else 0.0
        rank = i + 1
        dcg += relevance / np.log2(rank + 1)
    return dcg


def ndcg_at_k(recommended_items: list, relevant_items: set, k: int) -> float:
    actual_dcg = dcg_at_k(recommended_items, relevant_items, k)
    n_relevant_in_k = min(len(relevant_items), k)
    ideal_dcg = sum(1.0 / np.log2(i + 2) for i in range(n_relevant_in_k))
    if ideal_dcg == 0:
        return 0.0
    return actual_dcg / ideal_dcg


def evaluate_recommender(recommend_fn, users: list, test_relevant: dict, k: int = 5):
    precisions, recalls, ndcgs = [], [], []
    for user_id in users:
        if user_id not in test_relevant:
            continue
        relevant = test_relevant[user_id]
        recommended = recommend_fn(user_id)
        if len(recommended) == 0:
            continue
        precisions.append(precision_at_k(recommended, relevant, k))
        recalls.append(recall_at_k(recommended, relevant, k))
        ndcgs.append(ndcg_at_k(recommended, relevant, k))
    return {
        "precision_at_k": np.mean(precisions),
        "recall_at_k": np.mean(recalls),
        "ndcg_at_k": np.mean(ndcgs),
        "n_users_evaluated": len(precisions),
    }