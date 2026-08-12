import numpy as np
from ratings_data import generate_synthetic_ratings, GENRES
from item_content import build_item_descriptions, add_cold_start_item
from content_based import build_item_vectors, recommend_content_based
from matrix_factorization import factorize_ratings, reconstruct_predictions, recommend_items_svd

ratings_df, items_df, user_genre_prefs, genre_to_idx = generate_synthetic_ratings()
items_df = build_item_descriptions(items_df)
items_df, ratings_df, cold_item_id = add_cold_start_item(items_df, ratings_df)

print("=" * 60)
print("SETUP: added one cold-start item with ZERO ratings")
print("=" * 60)
print(f"New item: {cold_item_id}")
print(f"Ratings for this item: {ratings_df[cold_item_id].notna().sum()} / {ratings_df.shape[0]}")

print("\n" + "=" * 60)
print("PART 1: CAN CF/SVD RECOMMEND THE COLD-START ITEM?")
print("=" * 60)
user_factors, item_factors, user_means, sigma = factorize_ratings(ratings_df, n_factors=8)
predicted_df = reconstruct_predictions(user_factors, item_factors, user_means, ratings_df)
test_user = "user_0"
svd_recs = recommend_items_svd(ratings_df, predicted_df, test_user, n=32)
cold_item_rank = next((i for i, (item, _) in enumerate(svd_recs) if item == cold_item_id), None)
print(f"SVD's ranking of the cold-start item: rank {cold_item_rank + 1 if cold_item_rank is not None else 'N/A'} / {len(svd_recs)}")
print("NOTE: this number is just user_mean + ~0 (near-zero item factors from an all-empty column)")

print("\n" + "=" * 60)
print("PART 2: CONTENT-BASED RECOMMENDATION FOR THE SAME USER")
print("=" * 60)
item_vectors, vectorizer = build_item_vectors(items_df)
content_recs = recommend_content_based(ratings_df, item_vectors, items_df, test_user, n=5)
for item_id, score in content_recs:
    genre = items_df[items_df["item_id"] == item_id]["genre"].values[0]
    marker = "  <-- COLD START ITEM" if item_id == cold_item_id else ""
    print(f"  {item_id} ({genre}): similarity {score:.4f}{marker}")

print("\n" + "=" * 60)
print("PART 3: AGGREGATE ACCURACY -- SAME TEST AS MONDAY/TUESDAY")
print("=" * 60)
matches, checked = 0, 0
for u_idx in range(ratings_df.shape[0]):
    user_id = f"user_{u_idx}"
    recs = recommend_content_based(ratings_df, item_vectors, items_df, user_id, n=5)
    if len(recs) < 3:
        continue
    rec_genres = [items_df[items_df["item_id"] == item]["genre"].values[0] for item, _ in recs]
    top_rec_genre = max(set(rec_genres), key=rec_genres.count)
    true_genre = GENRES[np.argmax(user_genre_prefs[u_idx])]
    matches += (top_rec_genre == true_genre)
    checked += 1

content_accuracy = matches / checked
print(f"Content-based: {matches}/{checked} ({content_accuracy:.1%})")
print(f"SVD: 58.3%   CF: 38.3%   Random: {1/len(GENRES):.1%}")