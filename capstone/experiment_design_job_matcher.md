# Experiment Design: TF-IDF Content-Based Job Recommendation Panel

## Hypothesis
Showing candidates a personalized 'Matched for You' job panel will increase application-start rate, without degrading recommendation diversity or introducing fairness gaps across candidate profiles.

## Primary Metric
Application-start rate
- Baseline rate: 6.00%
- Minimum detectable effect (MDE): 0.60% absolute (10.0% relative)
- Target rate: 6.60%
- Effect size (Cohen's h): 0.0247

## Sample Size & Duration
- Required sample size: 25,727 per group (51,454 total)
- Daily traffic available per group: 4,000
- Estimated duration: 7 days
- Alpha: 5%  |  Target power: 80%

## Guardrail Metrics
- Company/role-family diversity of the top-5 panel (entropy across topic clusters)
- Fairness check: match-score distribution across candidate profile variations that shouldn't affect fit (resume formatting/phrasing style)
- Time-to-first-application

## Stopping Rule
Fixed horizon: 7 days, checked ONCE at the end. No interim peeking.

## Decision Rule
Ship if: primary metric p < 0.05 AND all guardrails stay within tolerance.