"""
eval_split.py
Holds out a fraction of each user's HIGHLY-RATED items (>=4) as the
ground-truth "relevant" set. Models train only on what's left.
"""
import numpy as np
import pandas as pd


def train_test_split_ratings(ratings_df: pd.DataFrame, test_fraction: float = 0.3,
                               relevance_threshold: int = 4, seed: int = 42):
    rng = np.random.default_rng(seed)
    train_df = ratings_df.copy()
    test_relevant = {}

    for user_id in ratings_df.index:
        user_ratings = ratings_df.loc[user_id].dropna()
        liked_items = user_ratings[user_ratings >= relevance_threshold].index.tolist()
        if len(liked_items) < 2:
            continue

        n_holdout = max(1, int(len(liked_items) * test_fraction))
        holdout_items = rng.choice(liked_items, size=n_holdout, replace=False)

        train_df.loc[user_id, holdout_items] = np.nan
        test_relevant[user_id] = set(holdout_items)

    return train_df, test_relevant