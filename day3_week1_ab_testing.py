from ab_testing import (
    required_sample_size, power_at_sample_size, simulate_ab_test, cohens_h
)

BASELINE_RATE = 0.05
TARGET_RATE = 0.06

print("=" * 60)
print("STEP 1: How big is this effect, really?")
print("=" * 60)
effect_size = cohens_h(BASELINE_RATE, TARGET_RATE)
print(f"Baseline rate: {BASELINE_RATE:.1%}   Target rate: {TARGET_RATE:.1%}")
print(f"Raw difference: {TARGET_RATE - BASELINE_RATE:.1%}")
print(f"Relative lift: {(TARGET_RATE - BASELINE_RATE) / BASELINE_RATE:.1%}")
print(f"Cohen's h: {effect_size:.4f}  -- by convention (0.2/0.5/0.8) this is a SMALL effect")

print("\n" + "=" * 60)
print("STEP 2: How many users do I need PER GROUP to reliably detect this?")
print("=" * 60)
n_needed = required_sample_size(BASELINE_RATE, TARGET_RATE, alpha=0.05, power=0.80)
print(f"Required sample size per group (80% power, alpha=0.05): {n_needed:,}")

print("\n" + "=" * 60)
print("STEP 3: What if I only had 500 users per group?")
print("=" * 60)
actual_n = 500
actual_power = power_at_sample_size(BASELINE_RATE, TARGET_RATE, actual_n)
print(f"With {actual_n} users per group, actual power is: {actual_power:.1%}")
print(f"Target was 80% -- this is {'UNDERPOWERED' if actual_power < 0.80 else 'adequately powered'}")

print("\n" + "=" * 60)
print("STEP 4: Prove the underpowered-test failure mode with real simulation")
print("=" * 60)
underpowered_hits = 0
correctly_powered_hits = 0
n_simulations = 20

for seed in range(n_simulations):
    result_underpowered = simulate_ab_test(BASELINE_RATE, TARGET_RATE, actual_n, seed=seed)
    result_correct = simulate_ab_test(BASELINE_RATE, TARGET_RATE, n_needed, seed=seed)
    underpowered_hits += result_underpowered["significant_at_005"]
    correctly_powered_hits += result_correct["significant_at_005"]

print(f"Underpowered (n={actual_n}/group):     detected real effect {underpowered_hits}/{n_simulations} times")
print(f"Correctly powered (n={n_needed}/group): detected real effect {correctly_powered_hits}/{n_simulations} times")
print("\nThe effect was REAL in every simulation -- the underpowered test just")
print("couldn't reliably find it, and would wrongly conclude 'no effect.'")