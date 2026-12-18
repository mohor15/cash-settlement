"""Before/after (pre-C1+C2 vs post-C1+C2) multi-seed validation matrix.

    python scripts/run_before_after_matrix.py --tag A
    python scripts/run_before_after_matrix.py --tag B

Runs seeds [42, 1, 2, 3, 7] x generations [80, 120], population=60 (DEFAULT_GA_CONFIG,
only random_seed/generations varied), under the SAME frozen scenario (SCENARIO_SEED),
and appends results tagged A or B to results/seed_sweep/before_after_validation/.

--tag identifies which code state this invocation is measuring (A = pre-C1+C2, B =
post-C1+C2) -- the caller is responsible for having the correct code on disk when
invoking each tag; this script does not modify chromosome.py/repair.py itself.

Must be run as a script (not `python -c ...`) on Windows for the same
ProcessPoolExecutor spawn-mode reason as the other scripts/ entry points.
"""

import argparse
import dataclasses
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.simulation_config import DEFAULT_GA_CONFIG, SCENARIO_SEED
from src.analytics.before_after_validation import build_row
from src.data.generator import generate_scenario
from src.optimization.ga_engine import run_ga

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
OUTPUT_DIR = os.path.join(RESULTS_DIR, "seed_sweep", "before_after_validation")

SEEDS = [42, 1, 2, 3, 7]
GENERATIONS = [80, 120]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True, choices=["A", "B"])
    args = parser.parse_args()

    print("=" * 70)
    print(f"Before/After Validation Matrix -- tag={args.tag}")
    print("=" * 70)

    scenario = generate_scenario(SCENARIO_SEED)
    print(f"\nFrozen scenario '{scenario.scenario_id}' (seed={SCENARIO_SEED}), reused for every run below.")

    rows = []
    for generations in GENERATIONS:
        for seed in SEEDS:
            config = dataclasses.replace(DEFAULT_GA_CONFIG, random_seed=seed, generations=generations)
            assert config.population_size == 60
            print(f"\n[tag={args.tag} seed={seed} generations={generations}] running GA ...")
            t0 = time.time()
            ga_result = run_ga(scenario, config)
            elapsed = time.time() - t0

            row = build_row(
                tag=args.tag, seed=seed, generations=generations, fitness_result=ga_result.best_fitness_result,
                scenario=scenario, chromosome=ga_result.best_chromosome, config=config, wall_clock_seconds=elapsed,
            )
            rows.append(row)
            print(f"[tag={args.tag} seed={seed} generations={generations}] done in {elapsed:.1f}s. "
                  f"fitness={row.best_fitness:,.2f} feasible={row.feasible} "
                  f"threshold_penalty={row.threshold_penalties:,.2f} no_op={row.corrected_no_op_count} "
                  f"subdollar={row.subdollar_enabled_gene_count}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, f"tag_{args.tag}.json")
    with open(out_path, "w") as f:
        json.dump([dataclasses.asdict(r) for r in rows], f, indent=2, default=str)
    print(f"\nSaved {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
