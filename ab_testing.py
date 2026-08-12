"""
ab_testing.py
Power analysis and sample size calculation for conversion-rate A/B tests.
"""
import numpy as np
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportions_ztest, proportion_effectsize


def cohens_h(baseline_rate: float, target_rate: float) -> float:
    """Effect size for a difference of proportions -- comparable across different baselines."""
    return proportion_effectsize(target_rate, baseline_rate)


def required_sample_size(baseline_rate: float, target_rate: float,
                          alpha: float = 0.05, power: float = 0.80) -> int:
    effect_size = cohens_h(baseline_rate, target_rate)
    analysis = NormalIndPower()
    n = analysis.solve_power(
        effect_size=abs(effect_size), alpha=alpha, power=power, alternative="two-sided"
    )
    return int(np.ceil(n))


def power_at_sample_size(baseline_rate: float, target_rate: float,
                          n_per_group: int, alpha: float = 0.05) -> float:
    effect_size = cohens_h(baseline_rate, target_rate)
    analysis = NormalIndPower()
    return analysis.power(
        effect_size=abs(effect_size), nobs1=n_per_group, alpha=alpha, alternative="two-sided"
    )


def simulate_ab_test(baseline_rate: float, true_target_rate: float,
                      n_per_group: int, seed: int = 42):
    rng = np.random.default_rng(seed)
    control_conversions = rng.binomial(n_per_group, baseline_rate)
    treatment_conversions = rng.binomial(n_per_group, true_target_rate)

    counts = np.array([treatment_conversions, control_conversions])
    nobs = np.array([n_per_group, n_per_group])
    z_stat, p_value = proportions_ztest(counts, nobs)

    return {
        "observed_control_rate": control_conversions / n_per_group,
        "observed_treatment_rate": treatment_conversions / n_per_group,
        "z_stat": z_stat,
        "p_value": p_value,
        "significant_at_005": p_value < 0.05,
    }