"""Main experiment entry point.

    python scripts/run_experiment.py

Generates the frozen MarketScenario exactly once, runs the GA against it, evaluates a
set of random-baseline candidates under the EXACT SAME scenario/simulator/fitness
pipeline (no GA machinery involved in the baseline), prints a comparison table, and
saves JSON/CSV/Markdown results under results/.

Must be run as a script (not `python -c ...`) on Windows: ProcessPoolExecutor uses the
'spawn' start method here, which re-imports this file as a module in each worker
process, so the multiprocessing entry point must sit behind `if __name__ == "__main__"`.
"""

import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.simulation_config import (
    DEFAULT_GA_CONFIG,
    RANDOM_BASELINE_COUNT,
    RANDOM_BASELINE_SEED,
    REALISM_CONFIG,
    SCENARIO_SEED,
)
from src.analytics.comparison import average_baseline_fitness, build_comparison, pick_best_baseline
from src.analytics.narrative import build_strategy_summary, build_timeline_narrative, build_why_beat_random
from src.analytics.report import (
    format_bank_balance_summary,
    format_comparison_table,
    format_convergence,
    format_event_log,
    format_strategy_timeline,
    save_results,
)
from src.data.generator import generate_scenario
from src.optimization.chromosome import decode
from src.optimization.ga_engine import run_ga
from src.optimization.pair_withdraw_stats import PairWithdrawStats, count_withdrawals_by_state, format_report
from src.optimization.parallel_evaluator import evaluate_population
from src.optimization.population import generate_random_feasible_plan
from src.simulation.simulator import run_simulation

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def main() -> None:
    print("=" * 70)
    print("Cash Settlement Optimizer AI -- Experiment Runner")
    print("=" * 70)

    # 1-2. Generate and freeze the scenario ONCE for this experiment.
    scenario = generate_scenario(SCENARIO_SEED, realism=REALISM_CONFIG)
    print(f"\nFrozen scenario '{scenario.scenario_id}': {len(scenario.banks)} banks, "
          f"{len(scenario.currencies)} currencies, {len(scenario.obligations)} obligations, "
          f"{len(scenario.cash_flows)} cash flows.")

    # 3-5. Run the GA against the frozen scenario.
    config = DEFAULT_GA_CONFIG
    print(f"\nRunning GA: population={config.population_size}, generations={config.generations}, "
          f"parallel={config.parallel_evaluation}, max_workers={config.max_workers or 'auto'}")
    pair_withdraw_stats = PairWithdrawStats()
    t0 = time.time()
    ga_result = run_ga(scenario, config, stats=pair_withdraw_stats)
    ga_elapsed = time.time() - t0
    print(f"GA finished in {ga_elapsed:.1f}s. Best fitness={ga_result.best_fitness_result.fitness:,.2f} "
          f"feasible={ga_result.best_fitness_result.feasible}")

    # 6. Random baseline(s) -- same scenario, same simulator/fitness pipeline, no GA.
    baseline_rng = random.Random(RANDOM_BASELINE_SEED)
    baseline_chromosomes = [
        generate_random_feasible_plan(scenario, config, baseline_rng, f"random-{i}")
        for i in range(RANDOM_BASELINE_COUNT)
    ]
    baseline_results = evaluate_population(scenario, baseline_chromosomes, config)
    best_baseline = pick_best_baseline(baseline_results)
    best_baseline_index = next(i for i, r in enumerate(baseline_results) if r is best_baseline)
    best_baseline_chromosome = baseline_chromosomes[best_baseline_index]
    print(f"\nRandom baseline: {RANDOM_BASELINE_COUNT} candidates, best fitness="
          f"{best_baseline.fitness:,.2f}, avg fitness={average_baseline_fitness(baseline_results):,.2f}")

    # 7. Compare.
    comparison_rows = build_comparison(ga_result.best_fitness_result, best_baseline)
    print("\n" + format_comparison_table(comparison_rows))

    best_plan = decode(ga_result.best_chromosome, scenario, config)
    best_sim_result = run_simulation(scenario, best_plan)
    best_baseline_plan = decode(best_baseline_chromosome, scenario, config)
    best_baseline_sim_result = run_simulation(scenario, best_baseline_plan)

    print("\n" + format_convergence(ga_result))
    print("\n" + format_strategy_timeline(best_plan, scenario))
    print("\n" + format_bank_balance_summary(best_sim_result, scenario))
    print("\n" + format_event_log(best_sim_result))

    # Human-readable narrative: derived strictly from the executed event log, not the
    # raw chromosome (see src/analytics/narrative.py).
    narrative_lines = build_timeline_narrative(scenario, best_plan, best_sim_result)
    strategy_bullets = build_strategy_summary(scenario, best_plan, best_sim_result, ga_result.best_fitness_result.metrics)
    why_beat_random_bullets = build_why_beat_random(
        scenario, ga_result.best_fitness_result.metrics, best_sim_result,
        best_baseline.metrics, best_baseline_sim_result,
    )

    print("\n" + "=" * 70)
    print("WHAT DID THE GA ACTUALLY DECIDE?")
    print("=" * 70)
    print("Legend: [GA DECISION] = optimizer-selected action that executed  |  "
          "[EXOGENOUS] = scenario cash flow  |  [SETTLEMENT] = required obligation  |  "
          "[CONSEQUENCE] = simulator-generated result  |  [NO-OP / INVALID] = chromosome "
          "action that had no effect")
    for line in narrative_lines:
        print(line)

    print("\nGA's overall strategy:")
    for bullet in strategy_bullets:
        print(f"  - {bullet}")

    print("\n" + "=" * 70)
    print("WHY THIS BEAT RANDOM")
    print("=" * 70)
    for bullet in why_beat_random_bullets:
        print(f"  - {bullet}")

    # Read-only diagnostics on the pair_withdraw mutation operator / repair() invariant
    # -- observational only, see src/optimization/pair_withdraw_stats.py.
    final_enabled_withdrawals, final_disabled_withdrawals = count_withdrawals_by_state(ga_result.best_chromosome)
    print("\n" + format_report(pair_withdraw_stats, final_enabled_withdrawals, final_disabled_withdrawals))

    # 8. Save results.
    save_results(RESULTS_DIR, scenario, ga_result, best_plan, best_sim_result, comparison_rows)
    with open(os.path.join(RESULTS_DIR, "report.md"), "a") as f:
        f.write("\n## What Did The GA Actually Decide?\n\n")
        f.write("Legend: **[GA DECISION]** = optimizer-selected action that executed; "
                "**[EXOGENOUS]** = scenario cash flow; **[SETTLEMENT]** = required obligation; "
                "**[CONSEQUENCE]** = simulator-generated result; **[NO-OP / INVALID]** = chromosome "
                "action that had no effect.\n\n```\n")
        f.write("\n".join(narrative_lines))
        f.write("\n```\n\n### GA's Overall Strategy\n\n")
        for bullet in strategy_bullets:
            f.write(f"- {bullet}\n")
        f.write("\n### Why This Beat Random\n\n")
        for bullet in why_beat_random_bullets:
            f.write(f"- {bullet}\n")
    print(f"\nResults saved to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
