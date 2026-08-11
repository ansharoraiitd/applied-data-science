"""
text_preprocessing.py
WHAT THIS DOES:
Reusable text cleaning + vectorization functions. Used across the
whole NLP week so preprocessing stays consistent.
"""
import re
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

nltk.download("stopwords", quiet=True)
STOPWORDS = set(stopwords.words("english"))


def clean_text(text: str) -> str:
    """
    Lowercase, strip punctuation/numbers, remove stopwords.
    A modeling decision, not just tidying — see DECISIONS.md.
    """
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 2]
    return " ".join(tokens)


def build_count_vectors(texts: list, max_features: int = 500):
    """Bag-of-words baseline — raw counts, no rarity weighting."""
    vectorizer = CountVectorizer(max_features=max_features)
    vectors = vectorizer.fit_transform(texts)
    return vectors, vectorizer


def build_tfidf_vectors(texts: list, max_features: int = 500):
    """TF-IDF — weights each word by frequency-in-doc x rarity-across-corpus."""
    vectorizer = TfidfVectorizer(max_features=max_features)
    vectors = vectorizer.fit_transform(texts)
    return vectors, vectorizer


def top_terms_by_tfidf(vectorizer, vectors, doc_index: int, top_n: int = 8):
    """
    For one document, return its highest-TF-IDF terms — the words
    that make THIS document distinctive versus the rest of the corpus.
    """
    feature_names = vectorizer.get_feature_names_out()
    row = vectors[doc_index].toarray().flatten()
    top_indices = row.argsort()[::-1][:top_n]
    return [(feature_names[i], round(row[i], 4)) for i in top_indices if row[i] > 0]