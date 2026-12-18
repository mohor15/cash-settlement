import dataclasses

from src.agents.contracts import ValidationReport
from src.agents.optimization_agent import run_optimization
from src.agents.validation_risk_agent import validate
from src.data.enums import ActionType
from src.data.generator import generate_scenario
from src.data.schemas import ActionGene, Chromosome, FitnessResult, GAConfig, ObligationDecision
from src.optimization.chromosome import decode
from src.optimization.fitness import compute_fitness
from src.optimization.ga_engine import GAResult
from src.simulation.metrics import compute_metrics
from src.simulation.simulator import run_simulation

SCENARIO = generate_scenario(2026)


def _small_config(**overrides):
    base = dict(population_size=12, generations=3, elite_count=2, tournament_size=3,
                mutation_rate=0.3, crossover_rate=0.8, random_seed=5,
                parallel_evaluation=False, max_discretionary_actions=6)
    base.update(overrides)
    return GAConfig(**base)


def _hold_gene(account_id):
    return ActionGene(enabled=False, action_type=ActionType.HOLD, time_slot=0,
                       our_account_id=account_id, counterparty_id=account_id, amount_fraction=0.0)


def _naive_obligation_genes():
    """Every obligation executed at its earliest_time -- mirrors tests/test_fitness.py's
    infeasible-plan fixture (_naive_decisions), reused here at the Chromosome level."""
    return [ObligationDecision(ob.obligation_id, ob.earliest_time) for ob in SCENARIO.obligations]


def _real_ga_result_for(chromosome: Chromosome, config: GAConfig) -> GAResult:
    """Builds a GAResult whose best_fitness_result is the ACTUAL, correctly computed
    result for `chromosome` -- used to construct fixtures the validator should agree
    with, as a baseline before deliberately corrupting one (see the mismatch test)."""

    plan = decode(chromosome, SCENARIO, config)
    result = run_simulation(SCENARIO, plan)
    metrics = compute_metrics(SCENARIO, result)
    fitness, feasible = compute_fitness(metrics, config)
    fitness_result = FitnessResult(chromosome_id=chromosome.chromosome_id, fitness=fitness,
                                    metrics=metrics, feasible=feasible)
    return GAResult(best_chromosome=chromosome, best_fitness_result=fitness_result)


def test_optimization_agent_returns_exactly_what_run_ga_returns():
    """The adapter must not alter the result in any way -- same object shape, same
    values as calling run_ga directly would produce for the same seed."""

    from src.optimization.ga_engine import run_ga

    config = _small_config()
    direct = run_ga(SCENARIO, config)
    via_agent = run_optimization(SCENARIO, config)

    assert via_agent.best_fitness_result.fitness == direct.best_fitness_result.fitness
    assert via_agent.best_fitness_result.feasible == direct.best_fitness_result.feasible
    assert len(via_agent.history) == len(direct.history)


def test_validate_matches_ga_on_a_real_small_ga_run():
    config = _small_config()
    ga_result = run_optimization(SCENARIO, config)

    report = validate(SCENARIO, config, ga_result)

    assert isinstance(report, ValidationReport)
    assert report.independent_recheck_matches_ga is True
    assert report.mismatch_details == ()
    assert report.feasible == ga_result.best_fitness_result.feasible
    assert report.hard_constraint_violations == ga_result.best_fitness_result.metrics.hard_constraint_violations
    assert len(report.obligations_met) + len(report.obligations_unfunded) <= len(SCENARIO.obligations)


def test_validate_reports_infeasible_for_a_genuinely_unfunded_chromosome():
    """No discretionary actions at all, every obligation pinned to earliest_time --
    ob_usd_1 (acc_a_usd opens at $0) cannot be funded, matching test_fitness.py's own
    established finding for this exact fixture shape."""

    config = _small_config()
    chromosome = Chromosome(chromosome_id="naive", obligation_genes=_naive_obligation_genes(),
                             action_genes=[_hold_gene(SCENARIO.accounts[0].account_id) for _ in range(2)])
    ga_result = _real_ga_result_for(chromosome, config)
    assert ga_result.best_fitness_result.feasible is False  # sanity check on the fixture itself

    report = validate(SCENARIO, config, ga_result)

    assert report.feasible is False
    assert "ob_usd_1" in report.obligations_unfunded
    assert report.independent_recheck_matches_ga is True  # the GA-reported result was accurate here
    assert report.mismatch_details == ()


def test_validate_flags_a_deliberate_mismatch_against_the_ga_reported_result():
    """Simulates a stale/buggy GA report (claims feasible=True, 0 hard violations, and
    an implausibly good fitness) against the SAME genuinely-infeasible chromosome used
    above -- the independent recheck must catch and enumerate every discrepancy."""

    config = _small_config()
    chromosome = Chromosome(chromosome_id="naive", obligation_genes=_naive_obligation_genes(),
                             action_genes=[_hold_gene(SCENARIO.accounts[0].account_id) for _ in range(2)])
    real = _real_ga_result_for(chromosome, config)
    real_metrics = real.best_fitness_result.metrics
    assert real.best_fitness_result.feasible is False

    wrong_metrics = dataclasses.replace(real_metrics, hard_constraint_violations=0)
    corrupted = GAResult(
        best_chromosome=chromosome,
        best_fitness_result=FitnessResult(chromosome_id="naive", fitness=999_999.0,
                                           metrics=wrong_metrics, feasible=True),
    )

    report = validate(SCENARIO, config, corrupted)

    assert report.independent_recheck_matches_ga is False
    assert len(report.mismatch_details) >= 3
    assert any("feasible" in m for m in report.mismatch_details)
    assert any("hard_constraint_violations" in m for m in report.mismatch_details)
    assert any("fitness" in m for m in report.mismatch_details)
    # The report's OWN fields must still reflect the true, independently-recomputed
    # state, never the corrupted GA-reported one -- this is the entire point of an
    # "independent" validator.
    assert report.feasible is False


def test_validate_identifies_no_op_actions():
    """A GBP REPAY with nothing outstanding anywhere in the chromosome is a genuine,
    deterministic no-op (src/simulation/borrowing_manager.py::process_repay's
    nothing_outstanding path) -- verified directly against the running code before
    being hardcoded here."""

    config = _small_config(max_discretionary_actions=1)
    repay_gene = ActionGene(enabled=True, action_type=ActionType.REPAY, time_slot=6,
                             our_account_id="acc_c_gbp", counterparty_id="bf_c", amount_fraction=0.3)
    chromosome = Chromosome(chromosome_id="repay-noop", obligation_genes=_naive_obligation_genes(),
                             action_genes=[repay_gene])
    ga_result = _real_ga_result_for(chromosome, config)

    report = validate(SCENARIO, config, ga_result)

    assert len(report.no_op_actions) == 1
    assert "REPAY" in report.no_op_actions[0]
    assert report.independent_recheck_matches_ga is True


def test_validate_return_type_holds_only_plain_data():
    config = _small_config()
    ga_result = run_optimization(SCENARIO, config)
    report = validate(SCENARIO, config, ga_result)

    assert isinstance(report.feasible, bool)
    assert isinstance(report.hard_constraint_violations, int)
    assert isinstance(report.obligations_met, tuple)
    assert isinstance(report.obligations_unfunded, tuple)
    assert all(isinstance(b, dict) for b in report.threshold_breaches)
    assert all(isinstance(m, dict) for m in report.cumulative_mechanism_flagged)
    assert all(isinstance(n, str) for n in report.no_op_actions)
    assert isinstance(report.strategy_timeline, tuple)
    assert all(isinstance(r, dict) for r in report.strategy_timeline)


def test_validate_populates_a_chronological_strategy_timeline_without_changing_the_verdict():
    """The additive strategy_timeline field summarizes the SAME re-simulation validate()
    already runs -- it must be chronological and must not perturb any verdict field."""

    config = _small_config()
    ga_result = run_optimization(SCENARIO, config)
    report = validate(SCENARIO, config, ga_result)

    tl = report.strategy_timeline
    assert len(tl) > 0
    assert [r["time"] for r in tl] == sorted(r["time"] for r in tl)
    assert {r["source"] for r in tl} <= {"GA_DECISION", "SIMULATOR", "OBLIGATION", "EXOGENOUS"}

    # verdict fields identical to a run of the pipeline that ignores the timeline
    assert report.feasible == ga_result.best_fitness_result.feasible
    assert report.hard_constraint_violations == ga_result.best_fitness_result.metrics.hard_constraint_violations
    assert report.independent_recheck_matches_ga is True
    assert report.mismatch_details == ()
