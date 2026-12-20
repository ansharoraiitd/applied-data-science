from jd_corpus import JD_CORPUS
from capstone.candidate_matcher import (
    build_jd_vectors, vectorize_candidate_profile, rank_jd_matches, explain_match
)

jd_vectors, vectorizer = build_jd_vectors(JD_CORPUS)

candidate_profile = """
Python machine learning deep learning scikit-learn PyTorch pandas numpy.
Classical ML algorithms random forest gradient boosting XGBoost LightGBM
hyperparameter tuning cross validation SHAP explainability. LangChain
LangGraph RAG retrieval augmented generation ChromaDB multi-agent systems
FastAPI Docker Google Cloud Run deployment. SQL data pipelines feature
engineering. NLP TF-IDF topic modeling multi-label classification.
A/B testing experimentation power analysis statistical significance.
Recommender systems collaborative filtering matrix factorization content
based filtering hybrid recommendation NDCG precision recall.
"""

candidate_vector = vectorize_candidate_profile(candidate_profile, vectorizer)

print("=" * 60)
print("TOP 10 JD MATCHES")
print("=" * 60)
matches = rank_jd_matches(candidate_vector, jd_vectors, JD_CORPUS, n=10)
for i, (title, score, tags) in enumerate(matches, 1):
    print(f"{i}. [{score:.4f}] {title}  tags: {tags}")

print("\n" + "=" * 60)
print("WHY did the top match score so high?")
print("=" * 60)
top_title = matches[0][0]
top_idx = next(i for i, jd in enumerate(JD_CORPUS) if jd["title"] == top_title)
explanation = explain_match(candidate_vector, jd_vectors[top_idx], vectorizer)
print(f"Top match: {top_title}")
for term, contribution in explanation:
    print(f"  {term}: {contribution:.4f}")