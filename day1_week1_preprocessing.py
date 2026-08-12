from jd_corpus import JD_CORPUS
from text_preprocessing import (
    clean_text, build_count_vectors, build_tfidf_vectors, top_terms_by_tfidf
)

titles = [jd["title"] for jd in JD_CORPUS]
raw_texts = [jd["text"] for jd in JD_CORPUS]

print("=" * 60)
print(f"CORPUS: {len(raw_texts)} real job descriptions")
print("=" * 60)

example_idx = 0
print(f"\nTitle: {titles[example_idx]}")
print(f"RAW:\n{raw_texts[example_idx][:300]}...")
cleaned_example = clean_text(raw_texts[example_idx])
print(f"\nCLEANED:\n{cleaned_example[:300]}...")

cleaned_texts = [clean_text(t) for t in raw_texts]
avg_before = sum(len(t.split()) for t in raw_texts) / len(raw_texts)
avg_after = sum(len(t.split()) for t in cleaned_texts) / len(cleaned_texts)
print(f"\nAvg words/doc before: {avg_before:.1f}  |  after: {avg_after:.1f}")

count_vectors, count_vectorizer = build_count_vectors(cleaned_texts)
tfidf_vectors, tfidf_vectorizer = build_tfidf_vectors(cleaned_texts)
print(f"\nVocab size (count): {len(count_vectorizer.get_feature_names_out())}")
print(f"Vocab size (tfidf): {len(tfidf_vectorizer.get_feature_names_out())}")

print("\n" + "=" * 60)
print("PROOF: TF-IDF surfaces distinctive terms, not just frequent ones")
print("=" * 60)
turbine_idx = titles.index("Data Scientist Gas Turbine Applications - GE")
cobblestone_idx = titles.index("Junior Data Scientist - Cobblestone Energy")
for idx in [turbine_idx, cobblestone_idx]:
    print(f"\nTitle: {titles[idx]}")
    print(f"Top TF-IDF terms: {top_terms_by_tfidf(tfidf_vectorizer, tfidf_vectors, idx)}")