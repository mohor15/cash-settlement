"""Tier-1 multi-seed convergence/stability validation sweep.

    python scripts/run_seed_sweep.py

Runs the GA under the SAME frozen MarketScenario (SCENARIO_SEED, generated once and
reused for every seed below) for a fixed list of GAConfig.random_seed values, holding
every other GAConfig field identical to config.simulation_config.DEFAULT_GA_CONFIG
(population=60, generations=40, parallel_evaluation=True, ...). Produces one aggregated
row per seed (CSV + JSON) plus a concise human-readable summary, for deciding whether the
residual INR threshold breach observed at seed 42 is idiosyncratic GA-convergence noise
or a recurring pattern across independent seeds.

Seed 42 is the pre-existing completed baseline and is NOT rerun here -- its row is built
from the already-persisted results/experiment_summary.json (see
src/analytics/sweep_report.py::build_existing_baseline_row). Only the other 9 seeds listed
in TIER1_NEW_SEEDS are actually executed by this script.

This script does not modify, and its output does not overwrite, anything produced by
scripts/run_experiment.py -- outputs go under results/seed_sweep/.

Must be run as a script (not `python -c ...`) on Windows: ProcessPoolExecutor uses the
'spawn' start method, which re-imports this file as a module in each worker process, so
the multiprocessing entry point must sit behind `if __name__ == "__main__"`.
"""

import dataclasses
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.simulation_config import DEFAULT_GA_CONFIG, RANDOM_BASELINE_COUNT, RANDOM_BASELINE_SEED, SCENARIO_SEED
from src.analytics.breach_analysis import compute_final_balances, compute_threshold_breaches
from src.analytics.sweep_report import build_existing_baseline_row, build_sweep_row, format_sweep_summary, save_sweep_outputs
from src.data.generator import generate_scenario
from src.optimization.chromosome import decode
from src.optimization.ga_engine import run_ga
from src.optimization.parallel_evaluator import evaluate_population
from src.optimization.population import generate_random_feasible_plan
from src.simulation.simulator import run_simulation

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
SWEEP_DIR = os.path.join(RESULTS_DIR, "seed_sweep")
EXISTING_BASELINE_SUMMARY_PATH = os.path.join(RESULTS_DIR, "experiment_summary.json")

EXISTING_BASELINE_SEED = 42
TIER1_NEW_SEEDS = [1, 2, 3, 7, 13, 21, 55, 89, 144]


def main() -> None:
    print("=" * 70)
    print("Cash Settlement Optimizer AI -- Multi-Seed Convergence/Stability Sweep (Tier 1)")
    print("=" * 70)

    scenario = generate_scenario(SCENARIO_SEED)
    print(f"\nFrozen scenario '{scenario.scenario_id}' (seed={SCENARIO_SEED}), reused for every GA seed below.")

    rows = []

    if not os.path.exists(EXISTING_BASELINE_SUMMARY_PATH):
        raise FileNotFoundError(
            f"Expected pre-existing baseline at {EXISTING_BASELINE_SUMMARY_PATH} (seed "
            f"{EXISTING_BASELINE_SEED} must not be rerun by this script -- run "
            "scripts/run_experiment.py first if this file is genuinely missing)."
        )
    with open(EXISTING_BASELINE_SUMMARY_PATH) as f:
        existing_summary = json.load(f)
    rows.append(build_existing_baseline_row(EXISTING_BASELINE_SEED, DEFAULT_GA_CONFIG.generations, existing_summary))
    print(f"\n[seed {EXISTING_BASELINE_SEED}] existing baseline loaded from {EXISTING_BASELINE_SUMMARY_PATH} (not rerun).")

    for seed in TIER1_NEW_SEEDS:
        config = dataclasses.replace(DEFAULT_GA_CONFIG, random_seed=seed)
        print(f"\n[seed {seed}] running GA: population={config.population_size}, "
              f"generations={config.generations}, parallel={config.parallel_evaluation} ...")
        t0 = time.time()
        ga_result = run_ga(scenario, config)
        elapsed = time.time() - t0

        best_plan = decode(ga_result.best_chromosome, scenario, config)
        best_sim_result = run_simulation(scenario, best_plan)
        breaches = compute_threshold_breaches(best_sim_result)
        final_balances = compute_final_balances(best_sim_result, scenario)

        row = build_sweep_row(
            seed=seed,
            generations=config.generations,
            ga_result=ga_result,
            plan=best_plan,
            breaches=breaches,
            final_balances=final_balances,
            wall_clock_seconds=elapsed,
        )
        rows.append(row)
        print(f"[seed {seed}] done in {elapsed:.1f}s. best_fitness={ga_result.best_fitness_result.fitness:,.2f} "
              f"feasible={ga_result.best_fitness_result.feasible} breaches={len(breaches)}")

    # Random baseline: same scenario/simulator/fitness pipeline, computed ONCE (it does not
    # depend on the GA seed) and reused for every row in the summary.
    baseline_rng = random.Random(RANDOM_BASELINE_SEED)
    baseline_chromosomes = [
        generate_random_feasible_plan(scenario, DEFAULT_GA_CONFIG, baseline_rng, f"random-{i}")
        for i in range(RANDOM_BASELINE_COUNT)
    ]
    baseline_results = evaluate_population(scenario, baseline_chromosomes, DEFAULT_GA_CONFIG)
    avg_baseline_fitness = sum(r.fitness for r in baseline_results) / len(baseline_results)

    save_sweep_outputs(SWEEP_DIR, rows)
    summary_text = format_sweep_summary(rows, avg_baseline_fitness)
    with open(os.path.join(SWEEP_DIR, "sweep_summary.md"), "w") as f:
        f.write(summary_text)

    print("\n" + summary_text)
    print(f"\nSweep outputs saved to {SWEEP_DIR}")


if __name__ == "__main__":
    main()
