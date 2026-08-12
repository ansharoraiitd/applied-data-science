"""
collaborative_filtering.py
User-based and item-based CF from scratch on cosine similarity.
"""
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


def compute_similarity_matrix(ratings_df: pd.DataFrame, axis: str = "user"):
    matrix = ratings_df.fillna(0).values
    if axis == "item":
        matrix = matrix.T
    sim = cosine_similarity(matrix)
    labels = ratings_df.columns if axis == "item" else ratings_df.index
    return pd.DataFrame(sim, index=labels, columns=labels)


def predict_rating_user_based(ratings_df: pd.DataFrame, user_sim: pd.DataFrame,
                                user_id: str, item_id: str, k: int = 5):
    if not np.isnan(ratings_df.loc[user_id, item_id]):
        return ratings_df.loc[user_id, item_id]

    item_raters = ratings_df[item_id].dropna()
    if len(item_raters) == 0:
        return np.nan

    similarities = user_sim.loc[user_id, item_raters.index]
    top_k = similarities.sort_values(ascending=False).head(k)
    top_k = top_k[top_k > 0]
    if len(top_k) == 0:
        return np.nan

    weights = top_k.values
    neighbor_ratings = item_raters[top_k.index].values
    return np.average(neighbor_ratings, weights=weights)


def recommend_items_user_based(ratings_df: pd.DataFrame, user_sim: pd.DataFrame,
                                  user_id: str, n: int = 5, k: int = 5):
    unrated_items = ratings_df.columns[ratings_df.loc[user_id].isna()]
    predictions = {}
    for item_id in unrated_items:
        pred = predict_rating_user_based(ratings_df, user_sim, user_id, item_id, k)
        if not np.isnan(pred):
            predictions[item_id] = pred
    ranked = sorted(predictions.items(), key=lambda x: x[1], reverse=True)
    return ranked[:n]