import numpy as np
from ratings_data import generate_synthetic_ratings, GENRES
from item_content import build_item_descriptions, add_cold_start_item
from eval_split import train_test_split_ratings
from ranking_metrics import evaluate_recommender
from collaborative_filtering import compute_similarity_matrix
from matrix_factorization import factorize_ratings, reconstruct_predictions
from content_based import build_item_vectors
from hybrid import get_cf_scores, get_svd_scores, get_content_scores, hybrid_recommend
from experiment_design import ExperimentDesign

ratings_df, items_df, user_genre_prefs, genre_to_idx = generate_synthetic_ratings()
items_df = build_item_descriptions(items_df)
items_df, ratings_df, cold_item_id = add_cold_start_item(items_df, ratings_df)
train_df, test_relevant = train_test_split_ratings(ratings_df, test_fraction=0.3)

user_sim = compute_similarity_matrix(train_df, axis="user")
user_factors, item_factors, user_means, sigma = factorize_ratings(train_df, n_factors=8)
predicted_df = reconstruct_predictions(user_factors, item_factors, user_means, train_df)
item_vectors, vectorizer = build_item_vectors(items_df)

K = 5
users = list(ratings_df.index)

print("=" * 60)
print("PART 1: HYBRID RECOMMENDER -- FORMAL EVALUATION")
print("=" * 60)
def hybrid_fn(user_id):
    cf_scores = get_cf_scores(train_df, user_sim, user_id)
    svd_scores = get_svd_scores(train_df, predicted_df, user_id)
    content_scores = get_content_scores(train_df, item_vectors, items_df, user_id)
    return hybrid_recommend(cf_scores, svd_scores, content_scores, weights=(0.3, 0.4, 0.3), n=K)

hybrid_results = evaluate_recommender(hybrid_fn, users, test_relevant, k=K)
print(f"Hybrid: Precision@{K}={hybrid_results['precision_at_k']:.4f}  Recall@{K}={hybrid_results['recall_at_k']:.4f}  NDCG@{K}={hybrid_results['ndcg_at_k']:.4f}")

print("\n" + "=" * 60)
print("PART 2: A/B TEST DESIGN -- SHIPPING THE HYBRID RECOMMENDER")
print("=" * 60)
experiment = ExperimentDesign(
    name="Hybrid Recommender for Homepage Carousel",
    hypothesis=(
        "Replacing the current single-method recommender with the hybrid "
        "CF+SVD+content model will increase carousel click-through rate, "
        "without degrading latency or recommendation diversity."
    ),
    primary_metric="Carousel click-through rate",
    baseline_rate=0.12,
    mde_absolute=0.012,
    daily_traffic_per_group=5000,
    guardrail_metrics=[
        "P95 page load latency -- hybrid calls 3 models per request",
        "Recommendation genre diversity (entropy of genres shown)",
        "Cold-start item impression share",
    ],
)
experiment.compute()
print(experiment.to_design_doc())
with open("experiment_design_hybrid_recommender.md", "w") as f:
    f.write(experiment.to_design_doc())