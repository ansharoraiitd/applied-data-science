"""
experiment_pitfalls.py
Simulates the peeking problem and novelty effects under known ground truth.
"""
import numpy as np
from statsmodels.stats.proportion import proportions_ztest


def simulate_one_experiment_with_daily_checks(control_rate: float, treatment_rate: float,
                                                daily_n: int, n_days: int, alpha: float = 0.05,
                                                seed: int = 0):
    rng = np.random.default_rng(seed)
    control_total, treatment_total = 0, 0
    control_conv, treatment_conv = 0, 0
    ever_significant = False
    final_significant = None

    for day in range(n_days):
        control_total += daily_n
        treatment_total += daily_n
        control_conv += rng.binomial(daily_n, control_rate)
        treatment_conv += rng.binomial(daily_n, treatment_rate)

        counts = np.array([treatment_conv, control_conv])
        nobs = np.array([treatment_total, control_total])
        _, p_value = proportions_ztest(counts, nobs)

        if p_value < alpha:
            ever_significant = True
        if day == n_days - 1:
            final_significant = p_value < alpha

    return ever_significant, final_significant


def compare_peeking_vs_fixed_horizon(control_rate: float, treatment_rate: float,
                                       daily_n: int, n_days: int,
                                       n_simulations: int = 300, alpha: float = 0.05):
    peeking_hits = 0
    fixed_horizon_hits = 0

    for seed in range(n_simulations):
        ever_sig, final_sig = simulate_one_experiment_with_daily_checks(
            control_rate, treatment_rate, daily_n, n_days, alpha, seed
        )
        peeking_hits += ever_sig
        fixed_horizon_hits += final_sig

    return {
        "peeking_false_positive_rate": peeking_hits / n_simulations,
        "fixed_horizon_false_positive_rate": fixed_horizon_hits / n_simulations,
        "n_simulations": n_simulations,
    }


def simulate_novelty_effect(baseline_rate: float, initial_lift: float, decay: float,
                              daily_n: int, n_days: int, seed: int = 42):
    rng = np.random.default_rng(seed)
    daily_results = []

    for day in range(n_days):
        true_treatment_rate = baseline_rate + initial_lift * (decay ** day)
        control_conv = rng.binomial(daily_n, baseline_rate)
        treatment_conv = rng.binomial(daily_n, true_treatment_rate)
        daily_results.append({
            "day": day,
            "true_treatment_rate": true_treatment_rate,
            "observed_control_rate": control_conv / daily_n,
            "observed_treatment_rate": treatment_conv / daily_n,
        })

    pooled_control = np.mean([d["observed_control_rate"] for d in daily_results])
    pooled_treatment = np.mean([d["observed_treatment_rate"] for d in daily_results])
    return daily_results, pooled_control, pooled_treatment