"""The GA coordinator: the only place that mutates population state, and only ever
after a generation's fitness results are all back from evaluate_population (a hard
barrier at each generation boundary -- see parallel_evaluator.py). Contains no cash/
simulation logic itself; it only orchestrates selection -> elitism -> crossover ->
mutation -> repair -> next generation, and evaluates via the simulator/fitness pipeline
through evaluate_population.

Elitism: the top `config.elite_count` chromosomes (by fitness) are copied unchanged into
the next generation before any tournament selection runs, e.g. with fitness [A=97, B=94,
C=91, D=88] and elite_count=2, A and B survive automatically; every remaining slot is
filled by tournament-selected parents (which may also include A or B) undergoing
crossover/mutation/repair.

Instrumentation: `run_ga()` and `_breed_next_generation()` accept an OPTIONAL
`stats: PairWithdrawStats` (see optimization/pair_withdraw_stats.py), threaded straight
through to every mutate()/repair() call so counts accumulate across the whole run. It
defaults to None everywhere, so any existing caller that doesn't pass it runs the exact
same code path as before -- no change to selection, crossover, elitism, breeding order,
or RNG consumption.
"""

import copy
import random
import statistics
from dataclasses import dataclass, field
from typing import Callable, Optional

from src.data.schemas import Chromosome, FitnessResult, GAConfig, MarketScenario
from src.optimization.crossover import crossover
from src.optimization.economic_ranking import genotype_key, is_feasible, pnl, rank_key
from src.optimization.mutation import mutate
from src.optimization.pair_withdraw_stats import PairWithdrawStats
from src.optimization.parallel_evaluator import evaluate_population
from src.optimization.population import evaluate_chromosome, initialize_population
from src.optimization.repair import repair
from src.optimization.selection import tournament_select


@dataclass
class GenerationStat:
    generation: int
    best_fitness: float
    avg_fitness: float
    feasible_count: int
    # --- GA v2 economic-mode diagnostics (all None in the v1 path) ---
    best_feasible_pnl: Optional[float] = None
    median_feasible_pnl: Optional[float] = None
    iqr_feasible_pnl: Optional[float] = None
    heuristic_pnl: Optional[float] = None
    improvement_over_heuristic: Optional[float] = None
    n_feasible_beating_heuristic: Optional[int] = None
    distinct_genotype_count: Optional[int] = None
    diversity_ratio: Optional[float] = None
    best_rank_key: Optional[list] = None
    invariant_ok: Optional[bool] = None


@dataclass
class GAResult:
    best_chromosome: Chromosome
    best_fitness_result: FitnessResult
    history: list[GenerationStat] = field(default_factory=list)
    final_population: list[Chromosome] = field(default_factory=list)
    final_fitness_results: list[FitnessResult] = field(default_factory=list)
    # --- GA v2 economic-mode fields (defaults preserve v1 GAResult shape) ---
    heuristic_fitness_result: Optional[FitnessResult] = None
    winner_is_feasible: bool = False
    winner_pnl: Optional[float] = None
    invariant_held_every_generation: bool = True


def _record_generation(gen: int, fitness_results: list[FitnessResult]) -> GenerationStat:
    values = [fr.fitness for fr in fitness_results]
    feasible_count = sum(1 for fr in fitness_results if fr.feasible)
    return GenerationStat(
        generation=gen,
        best_fitness=max(values),
        avg_fitness=sum(values) / len(values),
        feasible_count=feasible_count,
    )


def _update_best(
    best_chromosome,
    best_result,
    population: list[Chromosome],
    fitness_results: list[FitnessResult],
    rank_of: Optional[Callable[[FitnessResult], object]] = None,
):
    """v1: `rank_of=None` -> orders by `fr.fitness` exactly as before (byte-identical).
    v2 economic mode: `rank_of=rank_key` -> orders by the feasibility-first / P&L tuple."""
    if rank_of is None:
        rank_of = lambda fr: fr.fitness  # noqa: E731
    best_idx = max(range(len(population)), key=lambda i: rank_of(fitness_results[i]))
    if best_result is None or rank_of(fitness_results[best_idx]) > rank_of(best_result):
        return copy.deepcopy(population[best_idx]), fitness_results[best_idx]
    return best_chromosome, best_result


def _breed_next_generation(
    population: list[Chromosome],
    fitness_results: list[FitnessResult],
    scenario: MarketScenario,
    config: GAConfig,
    rng: random.Random,
    next_gen_number: int,
    stats: Optional[PairWithdrawStats] = None,
) -> list[Chromosome]:
    fitness_values = [fr.fitness for fr in fitness_results]
    ranked = sorted(range(len(population)), key=lambda i: fitness_values[i], reverse=True)

    next_population: list[Chromosome] = []
    for idx in ranked[: config.elite_count]:
        elite = copy.deepcopy(population[idx])
        elite.chromosome_id = f"gen{next_gen_number}-elite-{len(next_population)}"
        next_population.append(elite)

    child_counter = 0
    while len(next_population) < config.population_size:
        i_a = tournament_select(fitness_values, config.tournament_size, rng)
        i_b = tournament_select(fitness_values, config.tournament_size, rng)
        parent_a, parent_b = population[i_a], population[i_b]

        if rng.random() < config.crossover_rate:
            id_a, id_b = f"gen{next_gen_number}-{child_counter}", f"gen{next_gen_number}-{child_counter + 1}"
            child_counter += 2
            child_a, child_b = crossover(parent_a, parent_b, rng, id_a, id_b)
        else:
            child_a = copy.deepcopy(parent_a)
            child_a.chromosome_id = f"gen{next_gen_number}-{child_counter}"
            child_counter += 1
            child_b = copy.deepcopy(parent_b)
            child_b.chromosome_id = f"gen{next_gen_number}-{child_counter}"
            child_counter += 1

        mutate(child_a, scenario, config, rng, stats=stats)
        mutate(child_b, scenario, config, rng, stats=stats)
        repair(child_a, scenario, config, stats=stats)
        repair(child_b, scenario, config, stats=stats)

        next_population.append(child_a)
        if len(next_population) < config.population_size:
            next_population.append(child_b)

    return next_population


def run_ga(
    scenario: MarketScenario,
    config: GAConfig,
    stats: Optional[PairWithdrawStats] = None,
    *,
    economic_mode: bool = False,
    warm_start: bool = False,
) -> GAResult:
    """GA v1 by default. `economic_mode=True` swaps the selection/elitism/best-tracking
    ordering key from `fitness` to the feasibility-first / P&L `rank_key` (fitness is still
    computed and kept as a diagnostic). `warm_start=True` (economic mode only) seeds the
    initial population with the encoded deterministic heuristic + 7 perturbations, forces
    the heuristic and the best-feasible-P&L chromosome into the elite set every generation,
    and activates the duplicate-genotype diversity guard.

    `economic_mode=False` and `warm_start=False` -> the code below runs verbatim, so every
    existing caller (optimization_agent, scripts, tests) is byte-for-byte unaffected.
    """
    if economic_mode:
        return _run_ga_economic(scenario, config, stats=stats, warm_start=warm_start)

    rng = random.Random(config.random_seed)
    population = initialize_population(scenario, config, rng)

    history: list[GenerationStat] = []
    best_chromosome = None
    best_result = None
    fitness_results: list[FitnessResult] = []

    for gen in range(config.generations):
        fitness_results = evaluate_population(scenario, population, config)
        history.append(_record_generation(gen, fitness_results))
        best_chromosome, best_result = _update_best(best_chromosome, best_result, population, fitness_results)
        population = _breed_next_generation(population, fitness_results, scenario, config, rng, gen + 1, stats=stats)

    fitness_results = evaluate_population(scenario, population, config)
    history.append(_record_generation(config.generations, fitness_results))
    best_chromosome, best_result = _update_best(best_chromosome, best_result, population, fitness_results)

    return GAResult(
        best_chromosome=best_chromosome,
        best_fitness_result=best_result,
        history=history,
        final_population=population,
        final_fitness_results=fitness_results,
    )


# --------------------------------------------------------------------------- #
# GA v2 -- economic (P&L / feasibility-first) mode. Additive; never touched by v1.
# --------------------------------------------------------------------------- #

_ELITE_TAG_HEUR = "heur"


def _iqr(sorted_vals: list) -> Optional[float]:
    if not sorted_vals:
        return None
    if len(sorted_vals) < 4:
        return sorted_vals[-1] - sorted_vals[0]
    q = statistics.quantiles(sorted_vals, n=4)
    return q[2] - q[0]


def _record_generation_economic(
    gen: int,
    fitness_results: list[FitnessResult],
    population: list[Chromosome],
    n_ob: int,
    heuristic_pnl: Optional[float],
    best_result_so_far: Optional[FitnessResult],
    invariant_ok: Optional[bool],
) -> GenerationStat:
    values = [fr.fitness for fr in fitness_results]
    feas_pnls = sorted(pnl(fr.metrics) for fr in fitness_results if is_feasible(fr.metrics, n_ob))
    best_feasible_pnl = feas_pnls[-1] if feas_pnls else None
    n_beat = (
        sum(1 for x in feas_pnls if x > heuristic_pnl) if heuristic_pnl is not None else None
    )
    distinct = len({genotype_key(c) for c in population})
    imp = (
        best_feasible_pnl - heuristic_pnl
        if (best_feasible_pnl is not None and heuristic_pnl is not None)
        else None
    )
    return GenerationStat(
        generation=gen,
        best_fitness=max(values),
        avg_fitness=sum(values) / len(values),
        feasible_count=len(feas_pnls),  # STRICT feasibility (5/5 AND 0 hard violations)
        best_feasible_pnl=best_feasible_pnl,
        median_feasible_pnl=(statistics.median(feas_pnls) if feas_pnls else None),
        iqr_feasible_pnl=_iqr(feas_pnls),
        heuristic_pnl=heuristic_pnl,
        improvement_over_heuristic=imp,
        n_feasible_beating_heuristic=n_beat,
        distinct_genotype_count=distinct,
        diversity_ratio=distinct / len(population),
        best_rank_key=(list(rank_key(best_result_so_far, n_ob)) if best_result_so_far is not None else None),
        invariant_ok=invariant_ok,
    )


def _dedup_child(child: Chromosome, seen: set, scenario, config, rng, stats) -> Chromosome:
    """If `child`'s genotype is already present in the next generation, re-mutate it (up
    to 3 attempts, deterministic given `rng`). mutate()/crossover() themselves are not
    modified."""
    for _ in range(3):
        if genotype_key(child) not in seen:
            break
        mutate(child, scenario, config, rng, stats=stats)
        repair(child, scenario, config, stats=stats)
    return child


def _breed_next_generation_economic(
    population: list[Chromosome],
    fitness_results: list[FitnessResult],
    scenario: MarketScenario,
    config: GAConfig,
    rng: random.Random,
    next_gen_number: int,
    n_ob: int,
    forced_elites: Optional[list],
    dedup: bool,
    stats: Optional[PairWithdrawStats] = None,
) -> list[Chromosome]:
    """Like `_breed_next_generation` but orders by `rank_key`, optionally injects
    `forced_elites` (list of (chromosome, tag)) as the first elites -- deduplicated so a
    genotype (e.g. the heuristic) can occupy at most one elite slot -- and optionally runs
    the duplicate-genotype guard on bred children."""
    rank_values = [rank_key(fr, n_ob) for fr in fitness_results]
    ranked = sorted(range(len(population)), key=lambda i: rank_values[i], reverse=True)

    next_population: list[Chromosome] = []
    seen: set = set()

    def _place(chrom: Chromosome, cid: str) -> None:
        clone = copy.deepcopy(chrom)
        clone.chromosome_id = cid
        next_population.append(clone)
        seen.add(genotype_key(clone))

    for chrom, tag in (forced_elites or []):
        if chrom is None or len(next_population) >= config.elite_count:
            continue
        if genotype_key(chrom) in seen:  # heuristic-lineage / best-feasible cap: at most one slot each
            continue
        _place(chrom, f"gen{next_gen_number}-elite-{len(next_population)}-{tag}")

    for idx in ranked:
        if len(next_population) >= config.elite_count:
            break
        if genotype_key(population[idx]) in seen:
            continue
        _place(population[idx], f"gen{next_gen_number}-elite-{len(next_population)}-top")

    child_counter = 0
    while len(next_population) < config.population_size:
        i_a = tournament_select(rank_values, config.tournament_size, rng)
        i_b = tournament_select(rank_values, config.tournament_size, rng)
        parent_a, parent_b = population[i_a], population[i_b]

        if rng.random() < config.crossover_rate:
            id_a = f"gen{next_gen_number}-{child_counter}"
            id_b = f"gen{next_gen_number}-{child_counter + 1}"
            child_counter += 2
            child_a, child_b = crossover(parent_a, parent_b, rng, id_a, id_b)
        else:
            child_a = copy.deepcopy(parent_a)
            child_a.chromosome_id = f"gen{next_gen_number}-{child_counter}"
            child_counter += 1
            child_b = copy.deepcopy(parent_b)
            child_b.chromosome_id = f"gen{next_gen_number}-{child_counter}"
            child_counter += 1

        mutate(child_a, scenario, config, rng, stats=stats)
        mutate(child_b, scenario, config, rng, stats=stats)
        repair(child_a, scenario, config, stats=stats)
        repair(child_b, scenario, config, stats=stats)
        if dedup:
            child_a = _dedup_child(child_a, seen, scenario, config, rng, stats)
        next_population.append(child_a)
        seen.add(genotype_key(child_a))
        if len(next_population) < config.population_size:
            if dedup:
                child_b = _dedup_child(child_b, seen, scenario, config, rng, stats)
            next_population.append(child_b)
            seen.add(genotype_key(child_b))

    return next_population


def _run_ga_economic(
    scenario: MarketScenario,
    config: GAConfig,
    stats: Optional[PairWithdrawStats] = None,
    warm_start: bool = False,
) -> GAResult:
    n_ob = len(scenario.obligations)
    rank_of = lambda fr: rank_key(fr, n_ob)  # noqa: E731

    rng = random.Random(config.random_seed)

    heuristic_plan = None
    heuristic_chrom = None
    heuristic_fr = None
    heur_pnl = None
    if warm_start:
        from src.optimization.heuristic_seed import build_heuristic_plan, plan_to_chromosome

        heuristic_plan, _trace = build_heuristic_plan(scenario)
        heuristic_chrom, _dropped = plan_to_chromosome(heuristic_plan, scenario, config, "heuristic")
        repair(heuristic_chrom, scenario, config)
        heuristic_fr = evaluate_chromosome(scenario, heuristic_chrom, config)
        heur_pnl = pnl(heuristic_fr.metrics)

    population = initialize_population(scenario, config, rng, warm_start_plan=heuristic_plan)

    history: list[GenerationStat] = []
    best_chromosome = None
    best_result = None
    fitness_results: list[FitnessResult] = []
    invariant_all_ok = True
    dedup = warm_start

    def _step(gen: int, is_final: bool = False) -> None:
        nonlocal best_chromosome, best_result, invariant_all_ok
        best_chromosome, best_result = _update_best(
            best_chromosome, best_result, population, fitness_results, rank_of=rank_of
        )
        inv = None
        if heuristic_fr is not None and best_result is not None:
            inv = rank_of(best_result) >= rank_of(heuristic_fr)
            invariant_all_ok = invariant_all_ok and bool(inv)
        history.append(
            _record_generation_economic(gen, fitness_results, population, n_ob, heur_pnl, best_result, inv)
        )

    for gen in range(config.generations):
        fitness_results = evaluate_population(scenario, population, config)
        _step(gen)
        forced = None
        if warm_start:
            forced = [(heuristic_chrom, _ELITE_TAG_HEUR), (best_chromosome, "bestfeas")]
        population = _breed_next_generation_economic(
            population, fitness_results, scenario, config, rng, gen + 1, n_ob, forced, dedup, stats
        )

    fitness_results = evaluate_population(scenario, population, config)
    _step(config.generations, is_final=True)

    winner_chrom = best_chromosome
    winner_result = best_result
    return GAResult(
        best_chromosome=winner_chrom,
        best_fitness_result=winner_result,
        history=history,
        final_population=population,
        final_fitness_results=fitness_results,
        heuristic_fitness_result=heuristic_fr,
        winner_is_feasible=(winner_result is not None and is_feasible(winner_result.metrics, n_ob)),
        winner_pnl=(pnl(winner_result.metrics) if winner_result is not None else None),
        invariant_held_every_generation=invariant_all_ok,
    )
