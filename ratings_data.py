"""
ratings_data.py
Synthetic user-item ratings with KNOWN latent genre structure --
so recommendations can be checked against ground truth.
"""
import numpy as np
import pandas as pd

GENRES = ["Action", "Romance", "SciFi", "Comedy"]
ITEMS_PER_GENRE = 8
N_USERS = 60


def generate_synthetic_ratings(seed: int = 42):
    rng = np.random.default_rng(seed)

    items = []
    for genre in GENRES:
        for i in range(ITEMS_PER_GENRE):
            items.append({"item_id": f"{genre[:3]}_{i}", "genre": genre})
    items_df = pd.DataFrame(items)

    user_genre_prefs = rng.uniform(0.1, 1.0, size=(N_USERS, len(GENRES)))
    genre_to_idx = {g: i for i, g in enumerate(GENRES)}

    ratings = np.full((N_USERS, len(items_df)), np.nan)
    for u in range(N_USERS):
        n_rated = int(len(items_df) * 0.4)
        rated_items = rng.choice(len(items_df), size=n_rated, replace=False)
        for item_idx in rated_items:
            genre = items_df.iloc[item_idx]["genre"]
            pref = user_genre_prefs[u, genre_to_idx[genre]]
            raw_rating = 1 + pref * 4 + rng.normal(0, 0.5)
            ratings[u, item_idx] = np.clip(round(raw_rating), 1, 5)

    ratings_df = pd.DataFrame(
        ratings, index=[f"user_{i}" for i in range(N_USERS)],
        columns=items_df["item_id"].values
    )
    return ratings_df, items_df, user_genre_prefs, genre_to_idx