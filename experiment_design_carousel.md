# Experiment Design: Personalized Homepage Carousel

## Hypothesis
Replacing the static, editorially-curated homepage carousel with a personalized recommender will increase 7-day repeat purchase rate, without degrading page load time or increasing return/complaint rate.

## Primary Metric
7-day repeat purchase rate
- Baseline rate: 8.00%
- Minimum detectable effect (MDE): 0.80% absolute (10.0% relative)
- Target rate: 8.80%
- Effect size (Cohen's h): 0.0288

## Sample Size & Duration
- Required sample size: 18,863 per group (37,726 total)
- Daily traffic available per group: 3,000
- Estimated duration: 7 days
- Alpha: 5%  |  Target power: 80%

## Guardrail Metrics
- Page load time (p95) -- personalized carousel adds a model inference call
- Return/refund rate -- check recommender isn't just pushing impulse buys
- Support ticket rate -- catch any UX confusion from the new layout

## Stopping Rule
Fixed horizon: 7 days, checked ONCE at the end. No interim peeking.

## Decision Rule
Ship if: primary metric p < 0.05 AND all guardrails stay within tolerance.