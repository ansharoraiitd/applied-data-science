"""
candidate_matcher.py
Ranks the JD corpus by fit to a candidate's skill profile. Reuses
Week 1's TF-IDF and Week 2's content-based cosine-similarity logic directly.
"""
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from text_preprocessing import clean_text, build_tfidf_vectors


def build_jd_vectors(jd_corpus: list):
    cleaned_texts = [clean_text(jd["text"]) for jd in jd_corpus]
    vectors, vectorizer = build_tfidf_vectors(cleaned_texts, max_features=300)
    return vectors.toarray(), vectorizer


def vectorize_candidate_profile(candidate_text: str, vectorizer) -> np.ndarray:
    """Transforms (not fits) using the JD corpus's already-fitted vectorizer -- leakage-safe."""
    cleaned = clean_text(candidate_text)
    return vectorizer.transform([cleaned]).toarray()[0]


def rank_jd_matches(candidate_vector: np.ndarray, jd_vectors: np.ndarray,
                      jd_corpus: list, n: int = 10) -> list:
    similarities = cosine_similarity(candidate_vector.reshape(1, -1), jd_vectors)[0]
    ranked_indices = similarities.argsort()[::-1][:n]
    return [(jd_corpus[i]["title"], round(similarities[i], 4), jd_corpus[i]["tags"])
            for i in ranked_indices]


def explain_match(candidate_vector: np.ndarray, jd_vector: np.ndarray,
                    vectorizer, top_n: int = 8) -> list:
    contribution = candidate_vector * jd_vector
    feature_names = vectorizer.get_feature_names_out()
    top_indices = contribution.argsort()[::-1][:top_n]
    return [(feature_names[i], round(contribution[i], 4)) for i in top_indices if contribution[i] > 0]