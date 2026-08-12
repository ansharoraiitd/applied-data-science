# Experiment Design: Hybrid Recommender for Homepage Carousel

## Hypothesis
Replacing the current single-method recommender with the hybrid CF+SVD+content model will increase carousel click-through rate, without degrading latency or recommendation diversity.

## Primary Metric
Carousel click-through rate
- Baseline rate: 12.00%
- Minimum detectable effect (MDE): 1.20% absolute (10.0% relative)
- Target rate: 13.20%
- Effect size (Cohen's h): 0.0362

## Sample Size & Duration
- Required sample size: 11,999 per group (23,998 total)
- Daily traffic available per group: 5,000
- Estimated duration: 3 days
- Alpha: 5%  |  Target power: 80%

## Guardrail Metrics
- P95 page load latency -- hybrid calls 3 models per request
- Recommendation genre diversity (entropy of genres shown)
- Cold-start item impression share

## Stopping Rule
Fixed horizon: 3 days, checked ONCE at the end. No interim peeking.

## Decision Rule
Ship if: primary metric p < 0.05 AND all guardrails stay within tolerance.