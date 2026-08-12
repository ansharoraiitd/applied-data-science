from jd_corpus import JD_CORPUS
from capstone.capstone_report import generate_recommendation_report
from experiment_design import ExperimentDesign

candidate_profile = """
Python machine learning deep learning scikit-learn PyTorch pandas numpy.
Classical ML algorithms random forest gradient boosting XGBoost LightGBM
hyperparameter tuning cross validation SHAP explainability. LangChain
LangGraph RAG retrieval augmented generation ChromaDB multi-agent systems
FastAPI Docker Google Cloud Run deployment. SQL data pipelines feature
engineering. NLP TF-IDF topic modeling multi-label classification.
A/B testing experimentation power analysis statistical significance.
Recommender systems collaborative filtering matrix factorization content
based filtering hybrid recommendation NDCG precision recall.
"""

report = generate_recommendation_report(candidate_profile, JD_CORPUS, n_matches=5)
print(report)
with open("capstone/sample_report.md", "w") as f:
    f.write(report)

experiment = ExperimentDesign(
    name="TF-IDF Content-Based Job Recommendation Panel",
    hypothesis=(
        "Showing candidates a personalized 'Matched for You' job panel will "
        "increase application-start rate, without degrading recommendation "
        "diversity or introducing fairness gaps across candidate profiles."
    ),
    primary_metric="Application-start rate",
    baseline_rate=0.06,
    mde_absolute=0.006,
    daily_traffic_per_group=4000,
    guardrail_metrics=[
        "Company/role-family diversity of the top-5 panel (entropy across topic clusters)",
        "Fairness check: match-score distribution across candidate profile variations "
        "that shouldn't affect fit (resume formatting/phrasing style)",
        "Time-to-first-application",
    ],
)
experiment.compute()
print(experiment.to_design_doc())
with open("capstone/experiment_design_job_matcher.md", "w") as f:
    f.write(experiment.to_design_doc())