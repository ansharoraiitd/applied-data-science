import numpy as np
from ratings_data import generate_synthetic_ratings, GENRES
from matrix_factorization import (
    factorize_ratings, reconstruct_predictions, recommend_items_svd,
    check_latent_space_recovers_genre
)

ratings_df, items_df, user_genre_prefs, genre_to_idx = generate_synthetic_ratings()

print("=" * 60)
print("PART 1: SVD FACTORIZATION")
print("=" * 60)
N_FACTORS = 8
user_factors, item_factors, user_means, sigma = factorize_ratings(ratings_df, n_factors=N_FACTORS)
print(f"Singular values (descending): {np.round(sigma, 2)}")
predicted_df = reconstruct_predictions(user_factors, item_factors, user_means, ratings_df)

print("\n" + "=" * 60)
print("PART 2: DOES THE LATENT SPACE RECOVER GENRE STRUCTURE?")
print("=" * 60)
same_genre_sim, diff_genre_sim = check_latent_space_recovers_genre(item_factors, items_df)
print(f"Same-genre avg cosine similarity: {same_genre_sim:.4f}")
print(f"Diff-genre avg cosine similarity: {diff_genre_sim:.4f}")
print(f"Gap: {same_genre_sim - diff_genre_sim:.4f}")

print("\n" + "=" * 60)
print("PART 3: RECOMMENDATION ACCURACY -- SAME TEST AS MONDAY")
print("=" * 60)
matches, checked = 0, 0
for u_idx in range(ratings_df.shape[0]):
    user_id = f"user_{u_idx}"
    recs = recommend_items_svd(ratings_df, predicted_df, user_id, n=5)
    if len(recs) < 3:
        continue
    rec_genres = [items_df[items_df["item_id"] == item]["genre"].values[0] for item, _ in recs]
    top_rec_genre = max(set(rec_genres), key=rec_genres.count)
    true_genre = GENRES[np.argmax(user_genre_prefs[u_idx])]
    matches += (top_rec_genre == true_genre)
    checked += 1

svd_accuracy = matches / checked
print(f"SVD: {matches}/{checked} ({svd_accuracy:.1%})")
print(f"Monday's user-based CF: 38.3%   Random baseline: {1/len(GENRES):.1%}")