# Decision Log
A record of every technical choice I made and why.

---

## Week 1 — NLP

### Why TF-IDF over raw counts (Monday)
Raw word counts treat every word as equally informative. TF-IDF weights each
word by (how often it appears in this document) x log(N / how many documents
contain it at all). A word in every document gets its IDF term driven toward
zero, regardless of local frequency.

### Why I removed stopwords before vectorizing
Stopwords are high-frequency, near-zero-information. Leaving them in wastes
vocabulary dimensions on words that appear in almost every document equally,
diluting the signal from words that actually discriminate between documents.

### Honest nuance from today's output
"data" appeared in 19/26 documents and still surfaced as a top TF-IDF term
for the Cobblestone Energy JD specifically, despite low average TF-IDF weight
corpus-wide. TF-IDF = TF x IDF — a word repeated heavily within ONE document
can still outweigh a modest IDF penalty. The average being low is a corpus-
wide statement; any single document can still push a common word to the top
if it's locally repeated enough.