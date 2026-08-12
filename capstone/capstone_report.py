"""
capstone_report.py
Consolidates Monday's matching and Tuesday's topic layer into ONE
clean function -- the polished entry point for the capstone.
"""
from capstone.candidate_matcher import (
    build_jd_vectors, vectorize_candidate_profile, rank_jd_matches, explain_match
)
from capstone.topic_layer import fit_corpus_topics, get_candidate_topic_distribution


def generate_recommendation_report(candidate_text: str, jd_corpus: list, n_matches: int = 5) -> str:
    jd_vectors, vectorizer = build_jd_vectors(jd_corpus)
    candidate_vector = vectorize_candidate_profile(candidate_text, vectorizer)
    matches = rank_jd_matches(candidate_vector, jd_vectors, jd_corpus, n=n_matches)

    lda, count_vectorizer, doc_topic_matrix = fit_corpus_topics(jd_corpus, n_topics=5)
    candidate_topics = get_candidate_topic_distribution(candidate_text, lda, count_vectorizer)
    top_2_topics = candidate_topics.argsort()[::-1][:2]

    top_match_title = matches[0][0]
    top_match_idx = next(i for i, jd in enumerate(jd_corpus) if jd["title"] == top_match_title)
    explanation = explain_match(candidate_vector, jd_vectors[top_match_idx], vectorizer, top_n=6)

    lines = ["# Job Match Report\n", f"## Top {n_matches} Matches\n"]
    for i, (title, score, tags) in enumerate(matches, 1):
        lines.append(f"{i}. **{title}** (fit score: {score:.3f})")
        lines.append(f"   tags: {', '.join(tags)}")
    lines.append(f"\n## Role Family Affinity (top 2, not forced to a single label)\n")
    for topic_idx in top_2_topics:
        lines.append(f"- Topic {topic_idx}: {candidate_topics[topic_idx]:.1%} affinity")
    lines.append(f"\n## Why the top match scored highest\n")
    lines.append(f"Top match: **{top_match_title}**")
    for term, contribution in explanation:
        lines.append(f"- {term}: {contribution:.4f}")

    return "\n".join(lines)