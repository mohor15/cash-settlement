"""Tier-2 (80-generation) convergence validation.

    python scripts/run_seed_sweep_tier2.py

Re-runs 7 of the Tier-1 seeds -- the 4 that showed the cumulative-drain INR breach
pattern (7, 55, 89, 144) plus 3 clean USD-only-breach controls (3, 13, 21) -- under the
SAME frozen scenario and SAME GAConfig as Tier 1, changing only generations=80 (Tier 1
used 40). Tier-1's own 40-generation results are loaded from
results/seed_sweep/seed_sweep.json for comparison and are NOT rerun.

Because generations is the only config difference and nothing in the GA loop body
depends on the total generation count, the first 40 generations of each Tier-2 run
reproduce the exact same RNG draws as the corresponding Tier-1 run for that seed. This
script checks that automatically after each run (best_fitness at this run's own
generation-40 checkpoint must exactly equal Tier-1's recorded best_fitness for that
seed) as a built-in internal-consistency verification, per the task's explicit request
to verify the 7 runs differ from Tier 1 only in generations=80.

Outputs go to results/seed_sweep/tier2_80gen.{json,csv} and tier2_summary.md -- Tier 1's
seed_sweep.* files are never opened for writing by this script.

Must be run as a script (not `python -c ...`) on Windows for the same ProcessPoolExecutor
spawn-mode reason as scripts/run_experiment.py / scripts/run_seed_sweep.py.
"""

import dataclasses
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.simulation_config import DEFAULT_GA_CONFIG, SCENARIO_SEED
from src.analytics.breach_analysis import compute_final_balances, compute_threshold_breaches
from src.analytics.tier2_report import build_tier2_row, format_tier2_summary, save_tier2_outputs
from src.data.generator import generate_scenario
from src.optimization.chromosome import decode
from src.optimization.ga_engine import run_ga
from src.simulation.simulator import run_simulation

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
SWEEP_DIR = os.path.join(RESULTS_DIR, "seed_sweep")
TIER1_SUMMARY_PATH = os.path.join(SWEEP_DIR, "seed_sweep.json")

AFFECTED_SEEDS = [7, 55, 89, 144]
CONTROL_SEEDS = [3, 13, 21]
ALL_SEEDS = AFFECTED_SEEDS + CONTROL_SEEDS
TIER2_GENERATIONS = 80


def _verify_config_diff(seed: int) -> None:
    tier1_style_config = dataclasses.replace(DEFAULT_GA_CONFIG, random_seed=seed)
    tier2_config = dataclasses.replace(DEFAULT_GA_CONFIG, random_seed=seed, generations=TIER2_GENERATIONS)
    d1, d2 = dataclasses.asdict(tier1_style_config), dataclasses.asdict(tier2_config)
    diff_keys = [k for k in d1 if d1[k] != d2[k]]
    if diff_keys != ["generations"]:
        raise AssertionError(
            f"seed {seed}: Tier-2 config differs from Tier-1 in more than just "
            f"'generations' -- differing keys: {diff_keys}"
        )


def main() -> None:
    print("=" * 70)
    print("Cash Settlement Optimizer AI -- Tier 2 (80-Generation) Convergence Validation")
    print("=" * 70)

    if not os.path.exists(TIER1_SUMMARY_PATH):
        raise FileNotFoundError(
            f"Expected Tier-1 results at {TIER1_SUMMARY_PATH} -- run scripts/run_seed_sweep.py first."
        )
    with open(TIER1_SUMMARY_PATH) as f:
        tier1_rows = json.load(f)
    tier1_by_seed = {r["seed"]: r for r in tier1_rows}
    missing = [s for s in ALL_SEEDS if s not in tier1_by_seed]
    if missing:
        raise AssertionError(f"Tier-1 results are missing seeds required for Tier 2: {missing}")

    print("\nVerifying each Tier-2 config differs from its Tier-1 counterpart only in generations=80...")
    for seed in ALL_SEEDS:
        _verify_config_diff(seed)
    print(f"Verified for all {len(ALL_SEEDS)} seeds: {ALL_SEEDS}")

    scenario = generate_scenario(SCENARIO_SEED)
    print(f"\nFrozen scenario '{scenario.scenario_id}' (seed={SCENARIO_SEED}), reused for every seed below.")

    rows = []
    for seed in ALL_SEEDS:
        is_affected = seed in AFFECTED_SEEDS
        config = dataclasses.replace(DEFAULT_GA_CONFIG, random_seed=seed, generations=TIER2_GENERATIONS)
        print(f"\n[seed {seed}] ({'affected' if is_affected else 'control'}) running GA: "
              f"population={config.population_size}, generations={config.generations}, "
              f"parallel={config.parallel_evaluation} ...")
        t0 = time.time()
        ga_result = run_ga(scenario, config)
        elapsed = time.time() - t0

        best_plan = decode(ga_result.best_chromosome, scenario, config)
        best_sim_result = run_simulation(scenario, best_plan)
        breaches = compute_threshold_breaches(best_sim_result)
        final_balances = compute_final_balances(best_sim_result, scenario)

        row = build_tier2_row(
            seed=seed, is_affected_seed=is_affected, ga_result=ga_result, plan=best_plan,
            scenario=scenario, breaches=breaches, final_balances=final_balances,
            wall_clock_seconds=elapsed, tier1_row=tier1_by_seed[seed],
        )
        rows.append(row)

        consistency = "MATCH" if row.gen40_matches_tier1_exactly else "MISMATCH"
        print(f"[seed {seed}] done in {elapsed:.1f}s. gen40={row.best_fitness_gen40:,.2f} "
              f"gen80={row.best_fitness_gen80:,.2f} feasible={row.feasible} breaches={len(breaches)} "
              f"gen40_vs_tier1={consistency}")

    mismatches = [r.seed for r in rows if not r.gen40_matches_tier1_exactly]
    if mismatches:
        print(f"\nWARNING: gen-40 checkpoint did NOT exactly match Tier-1's recorded result for seeds: "
              f"{mismatches}. This would mean the Tier-2 runs are not a clean continuation of the Tier-1 "
              f"trajectory for those seeds -- treat comparisons for those seeds with caution.")
    else:
        print(f"\nInternal consistency check PASSED for all {len(rows)} seeds: each Tier-2 run's own "
              f"generation-40 best_fitness exactly matches Tier-1's recorded result for that seed.")

    save_tier2_outputs(SWEEP_DIR, rows)
    summary_text = format_tier2_summary(rows)
    with open(os.path.join(SWEEP_DIR, "tier2_summary.md"), "w") as f:
        f.write(summary_text)

    print("\n" + summary_text)
    print(f"\nTier-2 outputs saved to {SWEEP_DIR} (tier2_80gen.json, tier2_80gen.csv, tier2_summary.md).")
    print("Tier-1 outputs (seed_sweep.json/.csv/sweep_summary.md) were not modified.")


if __name__ == "__main__":
    main()
