import matplotlib.pyplot as plt
import numpy as np
from ab_testing import power_at_sample_size
from experiment_design import ExperimentDesign

print("=" * 60)
print("PART 1: POWER CURVES ACROSS EFFECT SIZES")
print("=" * 60)
baseline = 0.05
sample_sizes = np.arange(500, 20000, 500)
target_rates = [0.055, 0.06, 0.07]

plt.figure(figsize=(9, 6))
for target in target_rates:
    powers = [power_at_sample_size(baseline, target, int(n)) for n in sample_sizes]
    relative_lift = (target - baseline) / baseline
    plt.plot(sample_sizes, powers, label=f"{relative_lift:.0%} relative lift")
plt.axhline(0.80, color="gray", linestyle="--", alpha=0.6, label="80% power target")
plt.xlabel("Sample size per group")
plt.ylabel("Statistical power")
plt.title("Power vs. Sample Size, Across Different Effect Sizes")
plt.legend()
plt.tight_layout()
plt.savefig("power_curves.png")
print("Saved power_curves.png")

print("\n" + "=" * 60)
print("PART 2: FULL EXPERIMENT DESIGN DOC")
print("=" * 60)
experiment = ExperimentDesign(
    name="Personalized Homepage Carousel",
    hypothesis=(
        "Replacing the static, editorially-curated homepage carousel with "
        "a personalized recommender will increase 7-day repeat purchase rate, "
        "without degrading page load time or increasing return/complaint rate."
    ),
    primary_metric="7-day repeat purchase rate",
    baseline_rate=0.08,
    mde_absolute=0.008,
    daily_traffic_per_group=3000,
    guardrail_metrics=[
        "Page load time (p95) -- personalized carousel adds a model inference call",
        "Return/refund rate -- check recommender isn't just pushing impulse buys",
        "Support ticket rate -- catch any UX confusion from the new layout",
    ],
)
experiment.compute()
print(experiment.to_design_doc())
with open("experiment_design_carousel.md", "w") as f:
    f.write(experiment.to_design_doc())