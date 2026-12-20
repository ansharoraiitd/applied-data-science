# Applied Data Science — Recommenders, NLP, and A/B Testing

A week-by-week build covering recommender systems, text-based job
description analysis, and experiment design, ending in a capstone
that combines all three for a job-matching use case.

## Structure

Files are `dayN_weekM_*.py` — a build log, not a single polished
pipeline. Each is a working step; later files depend on earlier
ones rather than replacing them.

**Week 1 — Recommenders**
- `day1_week1_preprocessing.py` — data prep for the ratings corpus
- `day1_week2_collaborative_filtering.py`, `collaborative_filtering.py` — user/item-based CF
- `day2_week2_matrix_factorization.py`, `matrix_factorization.py` — latent factor models
- `day3_week2_content_based.py`, `content_based.py` — content-based recommendations
- `day5_week2_hybrid_and_ab_design.py`, `hybrid.py` — combining CF + content-based
- `day4_week2_evaluation.py`, `ranking_metrics.py`, `eval_split.py` — ranking metrics (not just accuracy)

**Week 1/3 — NLP on real job descriptions**
- `day2_week1_topics_multilabel.py`, `multi_label.py` — LDA topic modeling + multi-label classification on a real, small JD corpus
- `day2_week3_topics.py`, `topic_modeling.py`, `text_preprocessing.py`, `jd_corpus.py`

**Week 1/3 — Experiment design**
- `day3_week1_ab_testing.py`, `experiment_design.py`, `experiment_pitfalls.py`, `power_curves.png`
- `day4_week1_pitfalls.py` — common A/B testing mistakes, deliberately explored
- `day5_week1_experiment_design.py` — design write-ups: `experiment_design_carousel.md`, `experiment_design_hybrid_recommender.md`

**Capstone — job matcher** (`capstone/`)
- `candidate_matcher.py` — combines the recommender + NLP work into one matching system
- `capstone_report.py`, `sample_report.md` — generated output
- `experiment_design_job_matcher.md` — the experiment design for evaluating the matcher

## Honest findings, not just results

From the actual decision log (`DECISIONS.md`): TF-IDF was chosen
over raw word counts specifically to down-weight near-universal
words, but the corpus-level average can be misleading — in this
corpus, "data" appeared in 19 of 26 documents yet still surfaced as
a top TF-IDF term for one specific job description, because TF-IDF
multiplies a document-local term frequency by a corpus-wide IDF
penalty — a word can be common overall and still dominate one
document if it's repeated heavily there. Catching and explaining
that kind of result, not just reporting metrics, is the point of
keeping the decision log alongside the code.

## Running it

```bash
git clone https://github.com/ansharoraiitd/applied-data-science
pip install -r requirements.txt
python day1_week1_preprocessing.py   # then proceed day by day, or jump to:
python capstone/candidate_matcher.py
```

## Tech stack

Python · pandas · scikit-learn · NLTK/spaCy-style text preprocessing · NumPy
