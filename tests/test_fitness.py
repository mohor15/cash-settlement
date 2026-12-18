from src.data.enums import ActionType, CurrencyCode
from src.data.generator import generate_scenario
from src.data.schemas import CashAction, CashManagementPlan, GAConfig, ObligationDecision, SimulationMetrics
from src.optimization.fitness import compute_fitness
from src.simulation.metrics import compute_metrics
from src.simulation.simulator import run_simulation


def _naive_decisions(scenario):
    return [ObligationDecision(o.obligation_id, o.earliest_time) for o in scenario.obligations]


def test_infeasible_plan_is_marked_infeasible_with_large_penalty():
    s = generate_scenario(2026)
    plan = CashManagementPlan(obligation_decisions=_naive_decisions(s), actions=[])
    result = run_simulation(s, plan)
    metrics = compute_metrics(s, result)
    fitness, feasible = compute_fitness(metrics, GAConfig())
    assert feasible is False
    assert fitness < -1_000_000.0


def test_financed_plan_beats_unfinanced_plan():
    s = generate_scenario(2026)
    naive_plan = CashManagementPlan(obligation_decisions=_naive_decisions(s), actions=[])
    naive_metrics = compute_metrics(s, run_simulation(s, naive_plan))
    naive_fitness, naive_feasible = compute_fitness(naive_metrics, GAConfig())

    financed_actions = [
        CashAction(ActionType.BORROW, 540, CurrencyCode.USD, 200_000_000.0,
                   facility_id="bf_b", dest_account_id="acc_a_usd"),
    ]
    financed_plan = CashManagementPlan(obligation_decisions=_naive_decisions(s), actions=financed_actions)
    financed_metrics = compute_metrics(s, run_simulation(s, financed_plan))
    financed_fitness, financed_feasible = compute_fitness(financed_metrics, GAConfig())

    assert financed_feasible is True
    assert naive_feasible is False
    assert financed_fitness > naive_fitness


def test_rejected_actions_reduce_fitness_as_a_small_nonhard_penalty():
    """A chromosome whose decoded plan contains no-op genes (rejected borrow/repay/lend/
    withdraw/transfer/fx attempts) must score strictly worse than an otherwise-identical
    plan with none -- but the penalty must be small enough not to swamp real economic
    cost/benefit terms or masquerade as a hard-constraint violation."""

    baseline = SimulationMetrics(number_of_rejected_actions=0)
    with_noops = SimulationMetrics(number_of_rejected_actions=3)

    config = GAConfig()
    baseline_fitness, baseline_feasible = compute_fitness(baseline, config)
    noop_fitness, noop_feasible = compute_fitness(with_noops, config)

    assert noop_fitness < baseline_fitness
    assert baseline_feasible is True
    assert noop_feasible is True  # rejected actions are wasted potential, not a hard violation
    # the penalty must stay far below the hard-constraint penalty magnitude
    assert (baseline_fitness - noop_fitness) < config.hard_violation_penalty
