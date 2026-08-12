from jd_corpus import JD_CORPUS
from topic_modeling import print_top_words_per_topic
from capstone.candidate_matcher import build_jd_vectors, vectorize_candidate_profile, rank_jd_matches
from capstone.topic_layer import (
    fit_corpus_topics, get_candidate_topic_distribution, jds_in_topic,
    cross_check_matches_against_cluster
)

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

lda, count_vectorizer, doc_topic_matrix = fit_corpus_topics(JD_CORPUS, n_topics=5)
print_top_words_per_topic(lda, count_vectorizer, top_n=8)

candidate_topics = get_candidate_topic_distribution(candidate_profile, lda, count_vectorizer)
for i, prob in enumerate(candidate_topics):
    marker = "  <-- DOMINANT" if i == candidate_topics.argmax() else ""
    print(f"  Topic {i}: {prob:.4f}{marker}")

candidate_dominant_topic = candidate_topics.argmax()
cluster_jds = jds_in_topic(JD_CORPUS, doc_topic_matrix, candidate_dominant_topic)
print(f"\n{len(cluster_jds)} of {len(JD_CORPUS)} postings belong to this cluster: {cluster_jds}")

jd_vectors, vectorizer = build_jd_vectors(JD_CORPUS)
candidate_vector = vectorize_candidate_profile(candidate_profile, vectorizer)
monday_matches = rank_jd_matches(candidate_vector, jd_vectors, JD_CORPUS, n=10)

cross_check = cross_check_matches_against_cluster(
    monday_matches, JD_CORPUS, doc_topic_matrix, candidate_dominant_topic
)
agree_count = sum(r["matches_candidate_cluster"] for r in cross_check)
for r in cross_check:
    flag = "AGREE" if r["matches_candidate_cluster"] else "different cluster"
    print(f"  [{r['tfidf_score']:.4f}] topic {r['jd_topic']} ({flag}): {r['title']}")
print(f"\n{agree_count}/{len(cross_check)} of top-10 TF-IDF matches agree with the candidate's own cluster")