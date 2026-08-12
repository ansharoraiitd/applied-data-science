"""
experiment_design.py
Generates a full experiment design doc from a business scenario --
synthesizes Wednesday's power analysis and Thursday's pitfall lessons.
"""
from dataclasses import dataclass, field
from ab_testing import required_sample_size, cohens_h


@dataclass
class ExperimentDesign:
    name: str
    hypothesis: str
    primary_metric: str
    baseline_rate: float
    mde_absolute: float
    daily_traffic_per_group: int
    guardrail_metrics: list = field(default_factory=list)
    alpha: float = 0.05
    power: float = 0.80

    def target_rate(self) -> float:
        return self.baseline_rate + self.mde_absolute

    def compute(self):
        self.n_per_group = required_sample_size(
            self.baseline_rate, self.target_rate(), alpha=self.alpha, power=self.power
        )
        self.effect_size = cohens_h(self.baseline_rate, self.target_rate())
        self.duration_days = -(-self.n_per_group // self.daily_traffic_per_group)
        return self

    def to_design_doc(self) -> str:
        relative_mde = self.mde_absolute / self.baseline_rate
        doc = f"""
# Experiment Design: {self.name}

## Hypothesis
{self.hypothesis}

## Primary Metric
{self.primary_metric}
- Baseline rate: {self.baseline_rate:.2%}
- Minimum detectable effect (MDE): {self.mde_absolute:.2%} absolute ({relative_mde:.1%} relative)
- Target rate: {self.target_rate():.2%}
- Effect size (Cohen's h): {self.effect_size:.4f}

## Sample Size & Duration
- Required sample size: {self.n_per_group:,} per group ({self.n_per_group * 2:,} total)
- Daily traffic available per group: {self.daily_traffic_per_group:,}
- Estimated duration: {self.duration_days} days
- Alpha: {self.alpha:.0%}  |  Target power: {self.power:.0%}

## Guardrail Metrics
{chr(10).join(f'- {g}' for g in self.guardrail_metrics)}

## Stopping Rule
Fixed horizon: {self.duration_days} days, checked ONCE at the end. No interim peeking.

## Decision Rule
Ship if: primary metric p < {self.alpha} AND all guardrails stay within tolerance.
""".strip()
        return doc