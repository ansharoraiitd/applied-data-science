from jd_corpus import JD_CORPUS
from text_preprocessing import (
    clean_text, build_count_vectors, build_tfidf_vectors, top_terms_by_tfidf
)

titles = [jd["title"] for jd in JD_CORPUS]
raw_texts = [jd["text"] for jd in JD_CORPUS]

print("=" * 60)
print(f"CORPUS: {len(raw_texts)} real job descriptions")
print("=" * 60)

print("\n" + "=" * 60)
print("CLEANING — before vs after, on one real JD")
print("=" * 60)
example_idx = 0
print(f"Title: {titles[example_idx]}")
print(f"\nRAW:\n{raw_texts[example_idx][:300]}...")
cleaned_example = clean_text(raw_texts[example_idx])
print(f"\nCLEANED:\n{cleaned_example[:300]}...")

cleaned_texts = [clean_text(t) for t in raw_texts]
avg_words_before = sum(len(t.split()) for t in raw_texts) / len(raw_texts)
avg_words_after = sum(len(t.split()) for t in cleaned_texts) / len(cleaned_texts)
print(f"\nAvg words per doc before cleaning: {avg_words_before:.1f}")
print(f"Avg words per doc after cleaning:  {avg_words_after:.1f}")

print("\n" + "=" * 60)
print("COUNT VECTORS vs TF-IDF")
print("=" * 60)
count_vectors, count_vectorizer = build_count_vectors(cleaned_texts)
tfidf_vectors, tfidf_vectorizer = build_tfidf_vectors(cleaned_texts)
print(f"Vocabulary size (count): {len(count_vectorizer.get_feature_names_out())}")
print(f"Vocabulary size (tfidf): {len(tfidf_vectorizer.get_feature_names_out())}")

print("\n" + "=" * 60)
print("PROOF: TF-IDF surfaces DISTINCTIVE terms, not just frequent ones")
print("=" * 60)
turbine_idx = titles.index("Data Scientist Gas Turbine Applications - GE")
cobblestone_idx = titles.index("Junior Data Scientist - Cobblestone Energy")

for idx in [turbine_idx, cobblestone_idx]:
    print(f"\nTitle: {titles[idx]}")
    top_terms = top_terms_by_tfidf(tfidf_vectorizer, tfidf_vectors, idx, top_n=8)
    print(f"Top TF-IDF terms: {top_terms}")

feature_names = tfidf_vectorizer.get_feature_names_out()
if "data" in feature_names:
    data_idx = list(feature_names).index("data")
    count_feature_names = count_vectorizer.get_feature_names_out()
    if "data" in count_feature_names:
        data_count_idx = list(count_feature_names).index("data")
        print(f"\nWord 'data' — appears in how many docs: "
              f"{(count_vectors[:, data_count_idx].toarray() > 0).sum()} / {len(titles)}")
        print(f"Its average TF-IDF weight across the corpus: "
              f"{tfidf_vectors[:, data_idx].toarray().mean():.4f}  (low = down-weighted, as expected)")

print("\nDone. Compare the top terms above against each JD's actual title —")
print("they should feel genuinely distinctive to that specific role.")