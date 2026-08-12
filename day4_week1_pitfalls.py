from experiment_pitfalls import compare_peeking_vs_fixed_horizon, simulate_novelty_effect

print("=" * 60)
print("PART 1: THE PEEKING PROBLEM")
print("=" * 60)
TRUE_RATE = 0.05  # same for both -- no real effect exists
results = compare_peeking_vs_fixed_horizon(
    control_rate=TRUE_RATE, treatment_rate=TRUE_RATE,
    daily_n=200, n_days=14, n_simulations=300, alpha=0.05
)
print(f"Nominal alpha: 5.0%")
print(f"Fixed horizon (check once, at day 14):  {results['fixed_horizon_false_positive_rate']:.1%}")
print(f"Peeking (check every day, stop early):  {results['peeking_false_positive_rate']:.1%}")
print(f"Inflation factor: {results['peeking_false_positive_rate'] / results['fixed_horizon_false_positive_rate']:.1f}x")

print("\n" + "=" * 60)
print("PART 2: NOVELTY EFFECT")
print("=" * 60)
daily_results, pooled_control, pooled_treatment = simulate_novelty_effect(
    baseline_rate=0.05, initial_lift=0.05, decay=0.80, daily_n=500, n_days=10
)
print(f"{'Day':<5}{'True treatment rate':<22}{'Observed control':<20}{'Observed treatment':<20}")
for d in daily_results:
    print(f"{d['day']:<5}{d['true_treatment_rate']:.1%}{'':<15}"
          f"{d['observed_control_rate']:.1%}{'':<13}{d['observed_treatment_rate']:.1%}")
print(f"\nPooled -- control: {pooled_control:.1%}, treatment: {pooled_treatment:.1%}")
print(f"Pooled lift: {(pooled_treatment - pooled_control):.1%} points")
print(f"TRUE lift by day 9: {daily_results[-1]['true_treatment_rate'] - 0.05:.1%} points")

print("\n" + "=" * 60)
print("PART 3: GUARDRAIL METRICS")
print("=" * 60)
scenario = {
    "conversion_rate":     {"control": 0.052, "treatment": 0.061, "direction": "higher is better"},
    "page_load_time_ms":   {"control": 850,   "treatment": 1240,  "direction": "lower is better"},
    "support_tickets_per_1k_orders": {"control": 3.1, "treatment": 5.4, "direction": "lower is better"},
}
for metric, vals in scenario.items():
    control, treatment = vals["control"], vals["treatment"]
    pct_change = (treatment - control) / control
    good_direction = "higher is better" == vals["direction"]
    is_improvement = (pct_change > 0) == good_direction
    flag = "IMPROVED" if is_improvement else "DEGRADED"
    print(f"  {metric:<32} control={control}  treatment={treatment}  ({pct_change:+.1%})  --> {flag}")