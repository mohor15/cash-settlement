"""Population initialization and the shared single-chromosome evaluation function used
by both sequential and parallel evaluation paths (see parallel_evaluator.py)."""

import copy
import random
from typing import Optional

from src.data.schemas import CashManagementPlan, Chromosome, FitnessResult, GAConfig, MarketScenario
from src.optimization.chromosome import decode, max_time_slot, random_chromosome
from src.optimization.fitness import compute_fitness
from src.optimization.repair import repair
from src.simulation.metrics import compute_metrics
from src.simulation.simulator import run_simulation

# GA v2 warm-start layout for population_size=60 (see scratchpad/research_ga_v2_design.md §E).
_WARM_START_PERTURBATIONS = 7


def initialize_population(
    scenario: MarketScenario,
    config: GAConfig,
    rng: random.Random,
    warm_start_plan: Optional[CashManagementPlan] = None,
) -> list[Chromosome]:
    """Build the initial population.

    `warm_start_plan is None` (the default) -> the EXACT GA v1 path: `population_size`
    repaired-random chromosomes, byte-for-byte unchanged.

    `warm_start_plan` supplied (GA v2 economic + warm_start mode only) ->
      1 exact encoded heuristic chromosome
    + `_WARM_START_PERTURBATIONS` (7) lightly-perturbed heuristic chromosomes
    + (population_size - 1 - 7) repaired-random chromosomes (the v1 path, same order).
    Perturbations consume only the coordinator `rng` (no new RNG), 2 ops each drawn from
    {retime +/-1 slot, creep +/-0.02, toggle a disabled slot}; amounts are never resampled.
    """
    if warm_start_plan is None:
        population = []
        for i in range(config.population_size):
            chromosome = random_chromosome(scenario, config, rng, chromosome_id=f"gen0-{i}")
            repair(chromosome, scenario, config)
            population.append(chromosome)
        return population

    from src.optimization.heuristic_seed import plan_to_chromosome

    slot_cap = max_time_slot(scenario, config)
    heur, _dropped = plan_to_chromosome(warm_start_plan, scenario, config, "gen0-heuristic")
    repair(heur, scenario, config)
    population = [heur]

    for k in range(_WARM_START_PERTURBATIONS):
        c = copy.deepcopy(heur)
        c.chromosome_id = f"gen0-heur-perturb-{k}"
        _apply_two_perturbations(c, rng, slot_cap)
        repair(c, scenario, config)
        population.append(c)

    n_random = config.population_size - len(population)
    for i in range(n_random):
        chromosome = random_chromosome(scenario, config, rng, chromosome_id=f"gen0-{i}")
        repair(chromosome, scenario, config)
        population.append(chromosome)
    return population


def _apply_two_perturbations(chromosome: Chromosome, rng: random.Random, slot_cap: int) -> None:
    """Exactly two local moves on a copy of the heuristic chromosome. Deterministic given
    `rng`. Never resamples an amount; never changes obligation genes."""
    for _ in range(2):
        op = rng.choice(("retime", "creep", "toggle"))
        enabled = [g for g in chromosome.action_genes if g.enabled]
        disabled = [g for g in chromosome.action_genes if not g.enabled]
        if op == "retime" and enabled:
            g = rng.choice(enabled)
            g.time_slot = max(0, min(slot_cap, g.time_slot + rng.choice((-1, 1))))
        elif op == "creep" and enabled:
            g = rng.choice(enabled)
            g.amount_fraction = max(0.0, min(1.0, g.amount_fraction + rng.uniform(-0.02, 0.02)))
        elif op == "toggle" and disabled:
            rng.choice(disabled).enabled = True
        # else: chosen op has no valid target this iteration -> deterministic no-op


def evaluate_chromosome(scenario: MarketScenario, chromosome: Chromosome, config: GAConfig) -> FitnessResult:
    """Pure function: (frozen scenario, one chromosome, config) -> FitnessResult. Builds
    its own plan/simulator/metrics from scratch -- no shared state with any other
    evaluation. This is the exact function process-pool workers call in
    parallel_evaluator.py, and what the sequential path calls directly."""

    plan = decode(chromosome, scenario, config)
    result = run_simulation(scenario, plan)
    metrics = compute_metrics(scenario, result)
    fitness, feasible = compute_fitness(metrics, config)
    return FitnessResult(chromosome_id=chromosome.chromosome_id, fitness=fitness, metrics=metrics, feasible=feasible)


def generate_random_feasible_plan(scenario: MarketScenario, config: GAConfig, rng: random.Random, chromosome_id: str) -> Chromosome:
    """Used by the random baseline (scripts/run_experiment.py) -- generates ONE random
    candidate through the exact same chromosome/repair path as GA initialization, with
    no GA machinery involved."""

    chromosome = random_chromosome(scenario, config, rng, chromosome_id)
    repair(chromosome, scenario, config)
    return chromosome
