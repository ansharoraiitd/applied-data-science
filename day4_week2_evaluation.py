import numpy as np
from ratings_data import generate_synthetic_ratings, GENRES
from item_content import build_item_descriptions, add_cold_start_item
from eval_split import train_test_split_ratings
from ranking_metrics import ndcg_at_k, evaluate_recommender
from collaborative_filtering import compute_similarity_matrix, recommend_items_user_based
from matrix_factorization import factorize_ratings, reconstruct_predictions, recommend_items_svd
from content_based import build_item_vectors, recommend_content_based

print("=" * 60)
print("SANITY CHECK: NDCG against a hand-computed example")
print("=" * 60)
manual_ndcg = ndcg_at_k(["A", "B", "C", "D", "E"], {"C", "E"}, k=5)
expected = (1/np.log2(4) + 1/np.log2(6)) / (1/np.log2(2) + 1/np.log2(3))
print(f"Function output: {manual_ndcg:.4f}  |  Hand-calculated: {expected:.4f}  |  Match: {np.isclose(manual_ndcg, expected)}")

ratings_df, items_df, user_genre_prefs, genre_to_idx = generate_synthetic_ratings()
items_df = build_item_descriptions(items_df)
items_df, ratings_df, cold_item_id = add_cold_start_item(items_df, ratings_df)
train_df, test_relevant = train_test_split_ratings(ratings_df, test_fraction=0.3)

users = list(ratings_df.index)
K = 5

user_sim = compute_similarity_matrix(train_df, axis="user")
def cf_recommend(user_id):
    recs = recommend_items_user_based(train_df, user_sim, user_id, n=K, k=5)
    return [item for item, _ in recs]

user_factors, item_factors, user_means, sigma = factorize_ratings(train_df, n_factors=8)
predicted_df = reconstruct_predictions(user_factors, item_factors, user_means, train_df)
def svd_recommend(user_id):
    recs = recommend_items_svd(train_df, predicted_df, user_id, n=K)
    return [item for item, _ in recs]

item_vectors, vectorizer = build_item_vectors(items_df)
def content_recommend(user_id):
    recs = recommend_content_based(train_df, item_vectors, items_df, user_id, n=K)
    return [item for item, _ in recs]

print("\n" + "=" * 60)
print(f"FORMAL EVALUATION -- Precision@{K}, Recall@{K}, NDCG@{K}")
print("=" * 60)
for name, fn in [("User-based CF", cf_recommend), ("SVD", svd_recommend), ("Content-based", content_recommend)]:
    results = evaluate_recommender(fn, users, test_relevant, k=K)
    print(f"\n{name}: Precision@{K}={results['precision_at_k']:.4f}  Recall@{K}={results['recall_at_k']:.4f}  NDCG@{K}={results['ndcg_at_k']:.4f}")