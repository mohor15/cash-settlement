"""Statistical GA-vs-random comparison.

    python scripts/run_comparison.py

Runs the GA once and a larger batch of random-baseline candidates (default 30) against
the SAME frozen scenario, then reports best/average/worst random fitness alongside the
GA's fitness -- useful for showing the GA's advantage isn't a fluke of one lucky random
draw. Unlike run_experiment.py this does not save files; it is a quick console check.
"""

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.simulation_config import DEFAULT_GA_CONFIG, RANDOM_BASELINE_SEED, SCENARIO_SEED
from src.data.generator import generate_scenario
from src.optimization.ga_engine import run_ga
from src.optimization.parallel_evaluator import evaluate_population
from src.optimization.population import generate_random_feasible_plan

RANDOM_TRIALS = 30


def main() -> None:
    scenario = generate_scenario(SCENARIO_SEED)
    config = DEFAULT_GA_CONFIG

    print(f"Scenario: {scenario.scenario_id}. Running GA...")
    ga_result = run_ga(scenario, config)
    ga_fitness = ga_result.best_fitness_result.fitness

    print(f"Running {RANDOM_TRIALS} random baseline candidates...")
    rng = random.Random(RANDOM_BASELINE_SEED)
    chromosomes = [
        generate_random_feasible_plan(scenario, config, rng, f"random-{i}") for i in range(RANDOM_TRIALS)
    ]
    baseline_results = evaluate_population(scenario, chromosomes, config)
    fitness_values = sorted(r.fitness for r in baseline_results)
    feasible_count = sum(1 for r in baseline_results if r.feasible)

    print("\n" + "=" * 60)
    print(f"GA best fitness:          {ga_fitness:>18,.2f}  (feasible={ga_result.best_fitness_result.feasible})")
    print(f"Random best fitness:      {fitness_values[-1]:>18,.2f}")
    print(f"Random average fitness:   {sum(fitness_values) / len(fitness_values):>18,.2f}")
    print(f"Random worst fitness:     {fitness_values[0]:>18,.2f}")
    print(f"Random feasible count:    {feasible_count}/{RANDOM_TRIALS}")
    print(f"GA beats best random by:  {ga_fitness - fitness_values[-1]:>18,.2f}")


if __name__ == "__main__":
    main()
