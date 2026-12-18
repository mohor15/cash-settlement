"""Population evaluation: the parallel/sequential switch point (section 24).

`evaluate_population` is the ONLY function the GA engine calls to score a generation.
Internally it either runs a plain sequential loop or fans each chromosome out to its own
ProcessPoolExecutor worker -- the GA engine and the fitness/simulator code are IDENTICAL
either way; only this module's internals change.

Each worker call receives the frozen scenario, one chromosome, and the GA config, and
constructs its own simulator end-to-end inside `evaluate_chromosome` (src/optimization/
population.py) -- there is no shared/live simulator, event queue, cash state, metrics
object, or random generator passed between workers or between chromosomes. Every
argument and every returned FitnessResult is a plain, independently-constructed,
picklable dataclass, so process-pool workers never share mutable memory with the
coordinator or with each other.

Result ordering is index-aligned with the input population regardless of which worker
finishes first (futures are tracked by their originating index), so downstream GA logic
(elitism, selection) can assume `results[i]` corresponds to `population[i]`.

Determinism / parallel RNG note: the simulator itself is deterministic given (scenario,
plan) -- there is no RNG inside evaluate_chromosome. The only randomness in the whole
pipeline lives in the GA coordinator (selection/crossover/mutation, all driven by a
single `random.Random(config.random_seed)` instance that never leaves the coordinator
process). This means results are reproducible run-to-run for a fixed seed regardless of
parallel/sequential mode or worker count. The one caveat: relative wall-clock timing of
worker completion is not deterministic, but since nothing depends on completion order
(only on the fixed input index), this has no effect on the numbers produced.
"""

from concurrent.futures import ProcessPoolExecutor, as_completed

from src.data.schemas import Chromosome, FitnessResult, GAConfig, MarketScenario
from src.optimization.population import evaluate_chromosome


def evaluate_population(
    scenario: MarketScenario, population: list[Chromosome], config: GAConfig
) -> list[FitnessResult]:
    if config.parallel_evaluation:
        return _evaluate_parallel(scenario, population, config)
    return _evaluate_sequential(scenario, population, config)


def _evaluate_sequential(
    scenario: MarketScenario, population: list[Chromosome], config: GAConfig
) -> list[FitnessResult]:
    return [evaluate_chromosome(scenario, chromosome, config) for chromosome in population]


def _evaluate_parallel(
    scenario: MarketScenario, population: list[Chromosome], config: GAConfig
) -> list[FitnessResult]:
    results: list[FitnessResult] = [None] * len(population)  # type: ignore[list-item]
    with ProcessPoolExecutor(max_workers=config.max_workers) as executor:
        future_to_index = {
            executor.submit(evaluate_chromosome, scenario, chromosome, config): i
            for i, chromosome in enumerate(population)
        }
        for future in as_completed(future_to_index):
            i = future_to_index[future]
            results[i] = future.result()
    return results
