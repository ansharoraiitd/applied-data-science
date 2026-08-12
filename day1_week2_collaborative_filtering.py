import numpy as np
from ratings_data import generate_synthetic_ratings, GENRES
from collaborative_filtering import compute_similarity_matrix, recommend_items_user_based

ratings_df, items_df, user_genre_prefs, genre_to_idx = generate_synthetic_ratings()

print("=" * 60)
print("DATASET")
print("=" * 60)
n_ratings = ratings_df.notna().sum().sum()
n_possible = ratings_df.shape[0] * ratings_df.shape[1]
print(f"Users: {ratings_df.shape[0]}   Items: {ratings_df.shape[1]}")
print(f"Density: {n_ratings/n_possible:.1%}")

print("\n" + "=" * 60)
print("USER-BASED CF -- AGGREGATE VERIFICATION AGAINST TRUE HIDDEN PREFERENCE")
print("=" * 60)
user_sim = compute_similarity_matrix(ratings_df, axis="user")

matches = 0
checked = 0
for u_idx in range(ratings_df.shape[0]):
    user_id = f"user_{u_idx}"
    recs = recommend_items_user_based(ratings_df, user_sim, user_id, n=5, k=5)
    if len(recs) < 3:
        continue
    rec_genres = [items_df[items_df["item_id"] == item]["genre"].values[0] for item, _ in recs]
    top_rec_genre = max(set(rec_genres), key=rec_genres.count)
    true_genre = GENRES[np.argmax(user_genre_prefs[u_idx])]
    matches += (top_rec_genre == true_genre)
    checked += 1

print(f"Recommended-genre matched true hidden top genre: {matches}/{checked} ({matches/checked:.1%})")
print(f"Random chance baseline with {len(GENRES)} genres: {1/len(GENRES):.1%}")