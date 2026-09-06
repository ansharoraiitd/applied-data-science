from jd_corpus import JD_CORPUS
from text_preprocessing import clean_text, build_tfidf_vectors
from topic_modeling import fit_lda, print_top_words_per_topic, dominant_topic_per_doc
from multi_label import prepare_multilabel_targets, train_multilabel_classifier, evaluate_multilabel

titles = [jd["title"] for jd in JD_CORPUS]
raw_texts = [jd["text"] for jd in JD_CORPUS]
tags = [jd["tags"] for jd in JD_CORPUS]
cleaned_texts = [clean_text(t) for t in raw_texts]

print("=" * 60)
print("PART 1: TOPIC MODELING (LDA)")
print("=" * 60)
lda, count_vectorizer, doc_topic_matrix = fit_lda(cleaned_texts, n_topics=5)
print("\nTop words per discovered topic:")
print_top_words_per_topic(lda, count_vectorizer)
print("\nDominant topic per document:")
results = dominant_topic_per_doc(doc_topic_matrix, titles)
for title, topic, confidence in results:
    print(f"  Topic {topic} ({confidence:.2f}): {title}")

print("\n" + "=" * 60)
print("PART 2: MULTI-LABEL CLASSIFICATION")
print("=" * 60)
tfidf_vectors, tfidf_vectorizer = build_tfidf_vectors(cleaned_texts, max_features=300)
y, mlb = prepare_multilabel_targets(tags)
print(f"\nUnique tags across corpus ({len(mlb.classes_)}): {list(mlb.classes_)}")

# Trained and evaluated on the SAME 24 documents -- corpus is small,
# this is a fit-quality check, not a generalization claim.
classifier = train_multilabel_classifier(tfidf_vectors, y)
#predictions = evaluate_multilabel(classifier, tfidf_vectors, y, mlb.classes_)
predictions = evaluate_multilabel(
    classifier,
    tfidf_vectors,
    y,
    mlb.classes_,
    threshold=0.30
)

print("\nSample predictions vs actual tags (first 3 docs):")
for i in range(3):
    predicted_tags = mlb.inverse_transform(predictions[i:i+1])[0]
    print(f"\n  {titles[i]}")
    print(f"    Actual:    {tags[i]}")
    print(f"    Predicted: {list(predicted_tags)}")