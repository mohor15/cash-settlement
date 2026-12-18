"""Verifies sequential and parallel population evaluation agree exactly, given the same
scenario, population, and config -- the correctness requirement from section 29. Must be
run as a real module (not pytest's default in-process collection under -c) since
ProcessPoolExecutor uses 'spawn' on Windows: pytest handles this fine because it always
imports test files as real modules from disk.
"""

import random

from src.data.generator import generate_scenario
from src.data.schemas import GAConfig
from src.optimization.parallel_evaluator import evaluate_population
from src.optimization.population import initialize_population


def test_parallel_matches_sequential_exactly():
    scenario = generate_scenario(2026)
    config = GAConfig(population_size=16, generations=1, max_discretionary_actions=6, random_seed=5)
    rng = random.Random(config.random_seed)
    population = initialize_population(scenario, config, rng)

    seq_config = GAConfig(**{**config.__dict__, "parallel_evaluation": False})
    par_config = GAConfig(**{**config.__dict__, "parallel_evaluation": True, "max_workers": 2})

    seq_results = evaluate_population(scenario, population, seq_config)
    par_results = evaluate_population(scenario, population, par_config)

    assert len(seq_results) == len(par_results)
    for seq, par in zip(seq_results, par_results):
        assert seq.chromosome_id == par.chromosome_id
        assert seq.feasible == par.feasible
        assert abs(seq.fitness - par.fitness) < 1e-6
