"""
topic_layer.py
Assigns every JD, and the candidate, to a latent topic using Week 1's
LDA model -- reused, not rebuilt.
"""
import numpy as np
from topic_modeling import fit_lda
from text_preprocessing import clean_text


def fit_corpus_topics(jd_corpus: list, n_topics: int = 5):
    cleaned_texts = [clean_text(jd["text"]) for jd in jd_corpus]
    lda, count_vectorizer, doc_topic_matrix = fit_lda(cleaned_texts, n_topics=n_topics)
    return lda, count_vectorizer, doc_topic_matrix


def get_candidate_topic_distribution(candidate_text: str, lda, count_vectorizer) -> np.ndarray:
    """lda.transform(), NOT a fresh fit -- same vector space as the corpus."""
    cleaned = clean_text(candidate_text)
    count_vector = count_vectorizer.transform([cleaned])
    return lda.transform(count_vector)[0]


def jds_in_topic(jd_corpus: list, doc_topic_matrix: np.ndarray, topic_id: int) -> list:
    dominant_topics = doc_topic_matrix.argmax(axis=1)
    return [jd_corpus[i]["title"] for i in range(len(jd_corpus)) if dominant_topics[i] == topic_id]


def cross_check_matches_against_cluster(monday_matches: list, jd_corpus: list,
                                          doc_topic_matrix: np.ndarray,
                                          candidate_dominant_topic: int) -> dict:
    dominant_topics = doc_topic_matrix.argmax(axis=1)
    title_to_idx = {jd["title"]: i for i, jd in enumerate(jd_corpus)}
    results = []
    for title, score, tags in monday_matches:
        jd_topic = dominant_topics[title_to_idx[title]]
        results.append({
            "title": title, "tfidf_score": score, "jd_topic": jd_topic,
            "matches_candidate_cluster": (jd_topic == candidate_dominant_topic),
        })
    return results