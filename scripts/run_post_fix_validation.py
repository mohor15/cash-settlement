"""Post-fix multi-seed validation of the cumulative-liquidity repair against the
pre-fix Tier-1 baseline.

    python scripts/run_post_fix_validation.py

Runs the CURRENT (post-fix) implementation for the same 10 seeds used in Tier-1
(42, 1, 2, 3, 7, 13, 21, 55, 89, 144) under the SAME frozen scenario (SCENARIO_SEED),
population=60, generations=40, parallel_evaluation=True -- i.e. DEFAULT_GA_CONFIG with
only random_seed varied, identical to how Tier-1 was produced. The pre-fix baseline is
loaded from results/seed_sweep/seed_sweep.json and NOT rerun.

Outputs go to results/seed_sweep/post_fix_validation/ -- the pre-fix seed_sweep.*
files are never opened for writing by this script.

Must be run as a script (not `python -c ...`) on Windows for the same
ProcessPoolExecutor spawn-mode reason as the other scripts/ entry points.
"""

import dataclasses
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.simulation_config import DEFAULT_GA_CONFIG, SCENARIO_SEED
from src.analytics.breach_analysis import compute_threshold_breaches
from src.analytics.post_fix_validation import (
    build_post_fix_row,
    count_binding_cumulative_constraints,
    format_post_fix_summary,
    save_post_fix_outputs,
)
from src.data.generator import generate_scenario
from src.optimization.chromosome import decode
from src.optimization.ga_engine import run_ga
from src.simulation.simulator import run_simulation

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
SWEEP_DIR = os.path.join(RESULTS_DIR, "seed_sweep")
PRE_FIX_PATH = os.path.join(SWEEP_DIR, "seed_sweep.json")
OUTPUT_DIR = os.path.join(SWEEP_DIR, "post_fix_validation")

SEEDS = [42, 1, 2, 3, 7, 13, 21, 55, 89, 144]


def main() -> None:
    print("=" * 70)
    print("Cash Settlement Optimizer AI -- Post-Fix Cumulative-Liquidity Validation")
    print("=" * 70)

    if not os.path.exists(PRE_FIX_PATH):
        raise FileNotFoundError(f"Expected pre-fix baseline at {PRE_FIX_PATH} -- run scripts/run_seed_sweep.py first.")
    with open(PRE_FIX_PATH) as f:
        pre_fix_rows = json.load(f)
    pre_fix_by_seed = {r["seed"]: r for r in pre_fix_rows}
    missing = [s for s in SEEDS if s not in pre_fix_by_seed]
    if missing:
        raise AssertionError(f"Pre-fix baseline is missing seeds required for this comparison: {missing}")

    scenario = generate_scenario(SCENARIO_SEED)
    print(f"\nFrozen scenario '{scenario.scenario_id}' (seed={SCENARIO_SEED}), reused for every seed below.")
    print(f"Config: population={DEFAULT_GA_CONFIG.population_size}, generations={DEFAULT_GA_CONFIG.generations}, "
          f"parallel={DEFAULT_GA_CONFIG.parallel_evaluation}")

    rows = []
    for seed in SEEDS:
        config = dataclasses.replace(DEFAULT_GA_CONFIG, random_seed=seed)
        print(f"\n[seed {seed}] running GA ...")
        t0 = time.time()
        ga_result = run_ga(scenario, config)
        elapsed = time.time() - t0

        best_plan = decode(ga_result.best_chromosome, scenario, config)
        best_sim_result = run_simulation(scenario, best_plan)
        breaches = compute_threshold_breaches(best_sim_result)

        execute_time_by_obligation = {
            d.obligation_id: d.execute_time for d in ga_result.best_chromosome.obligation_genes
        }
        binding_info = count_binding_cumulative_constraints(ga_result.best_chromosome, scenario, config)

        row = build_post_fix_row(
            seed=seed, fitness_result=ga_result.best_fitness_result, plan=best_plan, scenario=scenario,
            execute_time_by_obligation=execute_time_by_obligation, breaches=breaches,
            binding_info=binding_info, pre_fix_row=pre_fix_by_seed[seed],
        )
        rows.append(row)
        print(f"[seed {seed}] done in {elapsed:.1f}s. post_fitness={row.post_fix_best_fitness:,.2f} "
              f"(pre={row.pre_fix_best_fitness:,.2f}, delta={row.fitness_delta:,.2f}) "
              f"feasible={row.feasible} mechanism_breaches={row.cumulative_mechanism_breach_count} "
              f"other_breach_accounts={row.non_mechanism_breach_accounts}")

    save_post_fix_outputs(OUTPUT_DIR, rows)
    summary_text = format_post_fix_summary(rows)
    with open(os.path.join(OUTPUT_DIR, "post_fix_summary.md"), "w") as f:
        f.write(summary_text)

    print("\n" + summary_text)
    print(f"\nPost-fix validation outputs saved to {OUTPUT_DIR}")
    print("Pre-fix outputs (results/seed_sweep/seed_sweep.*) were not modified.")


if __name__ == "__main__":
    main()
