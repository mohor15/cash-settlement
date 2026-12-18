"""GA v2 -- economic (P&L / feasibility-first) mode + heuristic warm start.

These tests are additive. They do NOT touch GA v1 behaviour: `run_ga` with
`economic_mode=False` (the default) runs the identical v1 code path, which
tests/test_ga.py already covers.
"""

from src.data.generator import generate_scenario
from src.data.schemas import FitnessResult, GAConfig, SimulationMetrics
from src.optimization.economic_ranking import genotype_key, is_feasible, pnl, rank_key
from src.optimization.ga_engine import (
    GAResult,
    _breed_next_generation_economic,
    _dedup_child,
    run_ga,
)
from src.optimization.heuristic_seed import (
    build_heuristic_plan,
    plan_to_chromosome,
    preflight_encoding,
)
from src.optimization.population import initialize_population
import random

SCEN = generate_scenario(2026)


def _fr(*, settled=5, hv=0, lend=0.0, borrow=0.0, transfer=0.0, fx=0.0, thr=0.0,
        liq=0.0, fitness=0.0):
    m = SimulationMetrics(
        total_lending_income=lend, total_borrowing_cost=borrow, transfer_cost=transfer,
        fx_cost=fx, threshold_penalties=thr, liquidity_shortfall=liq,
        settlement_obligations_met=settled, hard_constraint_violations=hv,
    )
    return FitnessResult(chromosome_id="x", fitness=fitness, metrics=m, feasible=(hv == 0))


def _v2_config(**over):
    base = dict(population_size=60, generations=5, elite_count=4, tournament_size=3,
                mutation_rate=0.15, crossover_rate=0.8, random_seed=42,
                parallel_evaluation=False, max_discretionary_actions=12)
    base.update(over)
    return GAConfig(**base)


# --------------------------------------------------------------------------- #
# 1-5  economic_ranking
# --------------------------------------------------------------------------- #


def test_feasible_beats_infeasible_regardless_of_pnl():
    feasible_low = _fr(settled=5, hv=0, lend=1.0)                 # P&L ~ +1
    infeasible_high = _fr(settled=4, hv=1, lend=10_000_000.0)     # huge "P&L" but infeasible
    assert rank_key(feasible_low) > rank_key(infeasible_high)
    # and a feasible with a large *loss* still beats any infeasible
    feasible_loss = _fr(settled=5, hv=0, thr=5_000_000.0)
    assert rank_key(feasible_loss) > rank_key(infeasible_high)


def test_feasible_ranking_is_purely_pnl():
    a = _fr(settled=5, hv=0, lend=300_000.0, borrow=50_000.0)                 # P&L +250k
    b = _fr(settled=5, hv=0, lend=300_000.0, borrow=50_000.0, thr=100_000.0)  # P&L +150k
    assert rank_key(a) > rank_key(b)
    assert rank_key(a) == (1, pnl(a.metrics))
    # idle_cash / cash_utilization / rejected_actions cannot change a feasible ranking
    c = _fr(settled=5, hv=0, lend=300_000.0, borrow=50_000.0)
    c.metrics.idle_cash = 9_999_999_999.0
    c.metrics.cash_utilization = 0.0
    c.metrics.number_of_rejected_actions = 25
    assert rank_key(c) == rank_key(a)


def test_infeasible_ranking_prefers_more_obligations_met():
    more = _fr(settled=4, hv=1)
    fewer = _fr(settled=3, hv=1)
    assert rank_key(more) > rank_key(fewer)


def test_infeasible_ranking_prefers_fewer_hard_violations():
    fewer = _fr(settled=4, hv=1)
    more = _fr(settled=4, hv=3)
    assert rank_key(fewer) > rank_key(more)


def test_infeasible_ranking_prefers_lower_liquidity_shortfall():
    low = _fr(settled=4, hv=1, liq=1_000.0)
    high = _fr(settled=4, hv=1, liq=500_000_000.0)
    assert rank_key(low) > rank_key(high)
    # liquidity_shortfall must NOT appear in a feasible ranking
    f1 = _fr(settled=5, hv=0, lend=100.0, liq=0.0)
    f2 = _fr(settled=5, hv=0, lend=100.0, liq=999_999_999.0)  # nonsensical but exercises the path
    assert rank_key(f1) == rank_key(f2)


# --------------------------------------------------------------------------- #
# 6  v1 initialization unchanged
# --------------------------------------------------------------------------- #


def test_v1_initialization_unchanged_when_warm_start_plan_is_none():
    cfg = _v2_config(population_size=16, random_seed=3)
    pop_a = initialize_population(SCEN, cfg, random.Random(3))
    pop_b = initialize_population(SCEN, cfg, random.Random(3))
    assert len(pop_a) == 16
    assert [genotype_key(c) for c in pop_a] == [genotype_key(c) for c in pop_b]
    assert [c.chromosome_id for c in pop_a] == [f"gen0-{i}" for i in range(16)]
    assert not any("heuristic" in c.chromosome_id or "perturb" in c.chromosome_id for c in pop_a)


def test_warm_start_initialization_layout_is_1_plus_7_plus_52():
    cfg = _v2_config()
    plan, _ = build_heuristic_plan(SCEN)
    pop = initialize_population(SCEN, cfg, random.Random(42), warm_start_plan=plan)
    assert len(pop) == 60
    assert pop[0].chromosome_id == "gen0-heuristic"
    assert [c.chromosome_id for c in pop[1:8]] == [f"gen0-heur-perturb-{k}" for k in range(7)]
    assert [c.chromosome_id for c in pop[8:]] == [f"gen0-{i}" for i in range(52)]


# --------------------------------------------------------------------------- #
# 7  heuristic encoding / repair idempotence
# --------------------------------------------------------------------------- #


def test_heuristic_chromosome_repair_is_idempotent_and_encoding_matches_exact():
    cfg = _v2_config()
    r = preflight_encoding(SCEN, cfg)
    assert r["repair_idempotent"] is True
    assert r["exact_feasible"] is True and r["encoded_feasible"] is True
    assert r["exact_obligations"] == 5 and r["encoded_obligations"] == 5
    assert r["exact_hard_violations"] == 0 and r["encoded_hard_violations"] == 0
    assert abs(r["exact_vs_encoded_delta"]) <= 5_000.0          # design tolerance
    assert r["n_actions_dropped_over_cap"] == 0


# --------------------------------------------------------------------------- #
# 8  duplicate guard
# --------------------------------------------------------------------------- #


def test_dedup_child_retries_until_genotype_is_distinct():
    cfg = _v2_config(mutation_rate=1.0)  # every gene mutates -> re-mutation always changes the genotype
    plan, _ = build_heuristic_plan(SCEN)
    base, _ = plan_to_chromosome(plan, SCEN, cfg, "c")
    import copy as _c
    twin = _c.deepcopy(base)
    seen = {genotype_key(base)}
    out = _dedup_child(twin, seen, SCEN, cfg, random.Random(1), None)
    assert genotype_key(out) not in seen


# --------------------------------------------------------------------------- #
# 9  heuristic elite cap
# --------------------------------------------------------------------------- #


def test_heuristic_elite_cannot_occupy_multiple_elite_slots():
    cfg = _v2_config(generations=1)
    plan, _ = build_heuristic_plan(SCEN)
    heur, _ = plan_to_chromosome(plan, SCEN, cfg, "heur")
    from src.optimization.repair import repair
    repair(heur, SCEN, cfg)
    from src.optimization.population import initialize_population as _init
    pop = _init(SCEN, cfg, random.Random(42), warm_start_plan=plan)
    from src.optimization.parallel_evaluator import evaluate_population
    frs = evaluate_population(SCEN, pop, cfg)
    heur_key = genotype_key(heur)
    nxt = _breed_next_generation_economic(
        pop, frs, SCEN, cfg, random.Random(42), 1, 5,
        forced_elites=[(heur, "heur"), (heur, "heur_dup")], dedup=True,
    )
    n_heur_in_elites = sum(1 for c in nxt[: cfg.elite_count] if genotype_key(c) == heur_key)
    assert n_heur_in_elites == 1


# --------------------------------------------------------------------------- #
# 10-12  end-to-end economic + warm start
# --------------------------------------------------------------------------- #


def test_best_feasible_chromosome_is_preserved_and_never_below_encoded_heuristic():
    cfg = _v2_config(generations=6)
    enc = preflight_encoding(SCEN, cfg)["encoded_heuristic_pnl"]
    res = run_ga(SCEN, cfg, economic_mode=True, warm_start=True)
    assert isinstance(res, GAResult)
    assert res.winner_is_feasible is True
    assert res.winner_pnl >= enc - 1e-6          # elitism protects the heuristic baseline
    # best_feasible_pnl in every generation is >= the heuristic P&L
    for h in res.history:
        assert h.best_feasible_pnl is not None
        assert h.best_feasible_pnl >= enc - 1e-6


def test_heuristic_invariant_holds_every_generation():
    cfg = _v2_config(generations=6)
    res = run_ga(SCEN, cfg, economic_mode=True, warm_start=True)
    assert res.invariant_held_every_generation is True
    assert all(h.invariant_ok is True for h in res.history)


def test_v2_is_deterministic_for_a_fixed_seed():
    cfg = _v2_config(generations=6)
    a = run_ga(SCEN, cfg, economic_mode=True, warm_start=True)
    b = run_ga(SCEN, cfg, economic_mode=True, warm_start=True)
    assert a.best_fitness_result.fitness == b.best_fitness_result.fitness
    assert a.winner_pnl == b.winner_pnl
    assert genotype_key(a.best_chromosome) == genotype_key(b.best_chromosome)
    assert [h.diversity_ratio for h in a.history] == [h.diversity_ratio for h in b.history]
    assert [h.best_feasible_pnl for h in a.history] == [h.best_feasible_pnl for h in b.history]
    assert [h.feasible_count for h in a.history] == [h.feasible_count for h in b.history]


def test_v1_path_is_untouched_and_generationstat_extra_fields_default_none():
    cfg = _v2_config(population_size=16, generations=4, random_seed=3)
    r1 = run_ga(SCEN, cfg)                       # no kwargs -> v1
    r2 = run_ga(SCEN, cfg)
    assert r1.best_fitness_result.fitness == r2.best_fitness_result.fitness
    assert r1.heuristic_fitness_result is None
    assert r1.winner_pnl is None
    for h in r1.history:
        assert h.best_feasible_pnl is None and h.diversity_ratio is None and h.invariant_ok is None
        assert h.best_fitness is not None and h.feasible_count is not None


def test_economic_mode_without_warm_start_runs_and_has_no_heuristic_reference():
    cfg = _v2_config(generations=5)
    res = run_ga(SCEN, cfg, economic_mode=True, warm_start=False)
    assert isinstance(res, GAResult)
    assert res.heuristic_fitness_result is None
    # winner is ranked feasibility-first: if any feasible was found, winner must be feasible
    assert res.winner_is_feasible == is_feasible(res.best_fitness_result.metrics, 5)
