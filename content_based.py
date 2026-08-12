"""
content_based.py
TF-IDF item vectors + rating-weighted user profile, cosine similarity
against ALL items -- including ones with zero ratings.
"""
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from text_preprocessing import clean_text, build_tfidf_vectors


def build_item_vectors(items_df: pd.DataFrame):
    cleaned = [clean_text(desc) for desc in items_df["description"]]
    vectors, vectorizer = build_tfidf_vectors(cleaned, max_features=200)
    return vectors.toarray(), vectorizer


def build_user_profile(ratings_df: pd.DataFrame, item_vectors: np.ndarray,
                         items_df: pd.DataFrame, user_id: str):
    user_ratings = ratings_df.loc[user_id].dropna()
    if len(user_ratings) == 0:
        return None

    item_id_to_idx = {item_id: i for i, item_id in enumerate(items_df["item_id"])}
    weighted_vectors, weights = [], []
    for item_id, rating in user_ratings.items():
        if item_id in item_id_to_idx:
            idx = item_id_to_idx[item_id]
            weighted_vectors.append(item_vectors[idx])
            weights.append(rating)

    weighted_vectors = np.array(weighted_vectors)
    weights = np.array(weights)
    return np.average(weighted_vectors, axis=0, weights=weights)


def recommend_content_based(ratings_df: pd.DataFrame, item_vectors: np.ndarray,
                              items_df: pd.DataFrame, user_id: str, n: int = 5):
    profile = build_user_profile(ratings_df, item_vectors, items_df, user_id)
    if profile is None:
        return []

    similarities = cosine_similarity(profile.reshape(1, -1), item_vectors)[0]
    rated_items = set(ratings_df.loc[user_id].dropna().index)
    item_ids = items_df["item_id"].values
    scored = [(item_ids[i], similarities[i]) for i in range(len(item_ids))
              if item_ids[i] not in rated_items]
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:n]