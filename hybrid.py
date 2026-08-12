"""
hybrid.py
Combines CF, SVD, and content-based scores into one hybrid ranking.
"""
import numpy as np


def get_cf_scores(train_df, user_sim, user_id: str) -> dict:
    from collaborative_filtering import predict_rating_user_based
    unrated = train_df.columns[train_df.loc[user_id].isna()]
    scores = {}
    for item_id in unrated:
        pred = predict_rating_user_based(train_df, user_sim, user_id, item_id, k=5)
        if not np.isnan(pred):
            scores[item_id] = pred
    return scores


def get_svd_scores(train_df, predicted_df, user_id: str) -> dict:
    unrated_mask = train_df.loc[user_id].isna()
    return predicted_df.loc[user_id][unrated_mask].to_dict()


def get_content_scores(train_df, item_vectors, items_df, user_id: str) -> dict:
    from content_based import build_user_profile
    from sklearn.metrics.pairwise import cosine_similarity
    profile = build_user_profile(train_df, item_vectors, items_df, user_id)
    if profile is None:
        return {}
    similarities = cosine_similarity(profile.reshape(1, -1), item_vectors)[0]
    rated_items = set(train_df.loc[user_id].dropna().index)
    item_ids = items_df["item_id"].values
    return {item_ids[i]: similarities[i] for i in range(len(item_ids)) if item_ids[i] not in rated_items}


def normalize_scores(scores: dict) -> dict:
    if len(scores) == 0:
        return {}
    values = np.array(list(scores.values()))
    min_v, max_v = values.min(), values.max()
    if max_v == min_v:
        return {k: 0.5 for k in scores}
    return {k: (v - min_v) / (max_v - min_v) for k, v in scores.items()}


def hybrid_recommend(cf_scores: dict, svd_scores: dict, content_scores: dict,
                       weights: tuple = (0.3, 0.4, 0.3), n: int = 5) -> list:
    w_cf, w_svd, w_content = weights
    cf_norm = normalize_scores(cf_scores)
    svd_norm = normalize_scores(svd_scores)
    content_norm = normalize_scores(content_scores)

    all_items = set(cf_norm) | set(svd_norm) | set(content_norm)
    combined = {}
    for item in all_items:
        combined[item] = (
            w_cf * cf_norm.get(item, 0) +
            w_svd * svd_norm.get(item, 0) +
            w_content * content_norm.get(item, 0)
        )
    ranked = sorted(combined.items(), key=lambda x: x[1], reverse=True)
    return [item for item, _ in ranked[:n]]