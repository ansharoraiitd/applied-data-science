"""
topic_modeling.py
LDA on the JD corpus — discovers latent topics without using tags.
"""
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer


def fit_lda(texts: list, n_topics: int = 5, max_features: int = 300):
    vectorizer = CountVectorizer(max_features=max_features, min_df=2)
    doc_term_matrix = vectorizer.fit_transform(texts)
    lda = LatentDirichletAllocation(n_components=n_topics, random_state=42, max_iter=50)
    doc_topic_matrix = lda.fit_transform(doc_term_matrix)
    return lda, vectorizer, doc_topic_matrix


def print_top_words_per_topic(lda, vectorizer, top_n: int = 10):
    feature_names = vectorizer.get_feature_names_out()
    for topic_idx, topic in enumerate(lda.components_):
        top_indices = topic.argsort()[::-1][:top_n]
        top_words = [feature_names[i] for i in top_indices]
        print(f"Topic {topic_idx}: {', '.join(top_words)}")


def dominant_topic_per_doc(doc_topic_matrix, titles: list):
    results = []
    for i, title in enumerate(titles):
        dominant = doc_topic_matrix[i].argmax()
        confidence = doc_topic_matrix[i][dominant]
        results.append((title, dominant, round(confidence, 3)))
    return results