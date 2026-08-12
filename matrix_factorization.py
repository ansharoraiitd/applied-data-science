"""
matrix_factorization.py
SVD-based CF -- learns latent factors jointly, verifies the latent
space actually recovers genre structure it was never told about.
"""
import numpy as np
import pandas as pd


def factorize_ratings(ratings_df: pd.DataFrame, n_factors: int = 8):
    user_means = ratings_df.mean(axis=1)
    filled = ratings_df.apply(lambda row: row.fillna(user_means[row.name]), axis=1)
    centered = filled.sub(user_means, axis=0).values

    U, sigma, Vt = np.linalg.svd(centered, full_matrices=False)

    U_k = U[:, :n_factors]
    sigma_k = sigma[:n_factors]
    Vt_k = Vt[:n_factors, :]

    user_factors = U_k * sigma_k
    item_factors = Vt_k.T

    return user_factors, item_factors, user_means, sigma_k


def reconstruct_predictions(user_factors, item_factors, user_means, ratings_df: pd.DataFrame):
    reconstructed = user_factors @ item_factors.T
    reconstructed = reconstructed + user_means.values.reshape(-1, 1)
    return pd.DataFrame(reconstructed, index=ratings_df.index, columns=ratings_df.columns)


def recommend_items_svd(ratings_df: pd.DataFrame, predicted_df: pd.DataFrame,
                          user_id: str, n: int = 5):
    unrated_mask = ratings_df.loc[user_id].isna()
    unrated_predictions = predicted_df.loc[user_id][unrated_mask]
    top_n = unrated_predictions.sort_values(ascending=False).head(n)
    return list(top_n.items())


def check_latent_space_recovers_genre(item_factors, items_df: pd.DataFrame):
    from sklearn.metrics.pairwise import cosine_similarity
    sim_matrix = cosine_similarity(item_factors)
    genres = items_df["genre"].values

    same_genre_sims, diff_genre_sims = [], []
    n = len(genres)
    for i in range(n):
        for j in range(i + 1, n):
            if genres[i] == genres[j]:
                same_genre_sims.append(sim_matrix[i, j])
            else:
                diff_genre_sims.append(sim_matrix[i, j])

    return np.mean(same_genre_sims), np.mean(diff_genre_sims)