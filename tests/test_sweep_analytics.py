import json
import tempfile
from dataclasses import asdict

from src.analytics.breach_analysis import (
    compute_final_balances,
    compute_threshold_breaches,
    draining_actions_for_account,
)
from src.analytics.sweep_report import (
    _convergence_diagnostics,
    build_existing_baseline_row,
    build_sweep_row,
    format_sweep_summary,
    save_sweep_outputs,
)
from src.data.enums import ActionType, CurrencyCode, EventType
from src.data.generator import generate_scenario
from src.data.schemas import (
    CashAction,
    CashManagementPlan,
    CashState,
    FitnessResult,
    SimulationEvent,
    SimulationMetrics,
    SimulationResult,
)
from src.optimization.ga_engine import GAResult, GenerationStat

SCENARIO = generate_scenario(2026)


def _sim_result(events, balances):
    return SimulationResult(
        events=events,
        final_state=CashState(time=1080, balances=balances),
        balance_timeline=[],
    )


def _breach_event(account_id, currency, amount, timestamp):
    return SimulationEvent(
        timestamp=timestamp, event_type=EventType.THRESHOLD_BREACH, account_id=account_id,
        currency=currency, amount=amount, description="Balance below minimum threshold",
    )


def test_compute_threshold_breaches_aggregates_per_account():
    events = [
        _breach_event("acc_d_inr", CurrencyCode.INR, 1_000_000.0, 960),
        _breach_event("acc_d_inr", CurrencyCode.INR, 500_000.0, 975),
        _breach_event("acc_a_usd", CurrencyCode.USD, 2_000_000.0, 600),
        # PENALTY_APPLIED events don't affect total_shortfall/breach_tick_count (those
        # come only from THRESHOLD_BREACH events) but ARE aggregated separately into
        # total_penalty -- see test_compute_threshold_breaches_also_aggregates_total_penalty.
        SimulationEvent(timestamp=960, event_type=EventType.PENALTY_APPLIED, account_id="acc_d_inr",
                         currency=CurrencyCode.INR, amount=12_685.88),
        SimulationEvent(timestamp=540, event_type=EventType.BORROWED, account_id="acc_a_usd",
                         currency=CurrencyCode.USD, amount=200_000_000.0),
    ]
    result = _sim_result(events, {"acc_d_inr": 995_000_000.0, "acc_a_usd": -1.0})

    breaches = compute_threshold_breaches(result)

    assert [b.account_id for b in breaches] == ["acc_a_usd", "acc_d_inr"]  # sorted by account_id
    inr = next(b for b in breaches if b.account_id == "acc_d_inr")
    assert inr.currency == CurrencyCode.INR
    assert inr.total_shortfall == 1_500_000.0
    assert inr.breach_tick_count == 2
    assert inr.first_breach_time == 960
    assert inr.last_breach_time == 975

    usd = next(b for b in breaches if b.account_id == "acc_a_usd")
    assert usd.breach_tick_count == 1
    assert usd.first_breach_time == usd.last_breach_time == 600


def test_compute_threshold_breaches_also_aggregates_total_penalty():
    """total_penalty sums PENALTY_APPLIED events per account -- the same events
    src/simulation/metrics.py sums (across all accounts) into
    SimulationMetrics.threshold_penalties -- independently of total_shortfall/
    breach_tick_count, which come only from THRESHOLD_BREACH events. Only one
    PENALTY_APPLIED event is supplied for acc_d_inr's two breach ticks here
    (deliberately, to prove total_penalty is its own independent sum, not derived from
    breach_tick_count); acc_a_usd has none, so its total_penalty defaults to 0.0."""

    events = [
        _breach_event("acc_d_inr", CurrencyCode.INR, 1_000_000.0, 960),
        _breach_event("acc_d_inr", CurrencyCode.INR, 500_000.0, 975),
        _breach_event("acc_a_usd", CurrencyCode.USD, 2_000_000.0, 600),
        SimulationEvent(timestamp=960, event_type=EventType.PENALTY_APPLIED, account_id="acc_d_inr",
                         currency=CurrencyCode.INR, amount=5_000.0),
        SimulationEvent(timestamp=975, event_type=EventType.PENALTY_APPLIED, account_id="acc_d_inr",
                         currency=CurrencyCode.INR, amount=2_500.0),
    ]
    result = _sim_result(events, {"acc_d_inr": 995_000_000.0, "acc_a_usd": -1.0})

    breaches = compute_threshold_breaches(result)

    inr = next(b for b in breaches if b.account_id == "acc_d_inr")
    assert inr.total_penalty == 7_500.0  # 5_000.0 + 2_500.0, summed independently of breach_tick_count

    usd = next(b for b in breaches if b.account_id == "acc_a_usd")
    assert usd.total_penalty == 0.0


def test_compute_threshold_breaches_empty_when_no_breach_events():
    result = _sim_result([SimulationEvent(timestamp=0, event_type=EventType.CASH_INFLOW)], {})
    assert compute_threshold_breaches(result) == []


def test_compute_final_balances_maps_every_scenario_account():
    balances = {a.account_id: 42.0 for a in SCENARIO.accounts}
    result = _sim_result([], balances)
    final = compute_final_balances(result, SCENARIO)
    assert set(final.keys()) == {a.account_id for a in SCENARIO.accounts}
    assert all(v == 42.0 for v in final.values())


def test_draining_actions_for_account_filters_and_sorts_by_time():
    plan = CashManagementPlan(actions=[
        CashAction(ActionType.LEND, 600, CurrencyCode.INR, 1.0, source_account_id="acc_d_inr", facility_id="lf_d"),
        CashAction(ActionType.FX_CONVERT, 525, CurrencyCode.INR, 2.0, source_account_id="acc_d_inr",
                   dest_account_id="acc_b_usd"),
        CashAction(ActionType.BORROW, 500, CurrencyCode.USD, 3.0, dest_account_id="acc_a_usd", facility_id="bf_b"),
    ])
    draining = draining_actions_for_account(plan, "acc_d_inr")
    assert [a.time for a in draining] == [525, 600]
    assert all(a.source_account_id == "acc_d_inr" for a in draining)


def test_convergence_diagnostics_reads_gen30_gen40_and_plateau():
    history = [{"generation": g, "best_fitness": -100.0} for g in range(28)]
    history += [{"generation": 28, "best_fitness": -50.0}]
    history += [{"generation": g, "best_fitness": -10.0} for g in range(29, 41)]

    diag = _convergence_diagnostics(history)

    assert diag["best_fitness_gen30"] == -10.0
    assert diag["best_fitness_gen40"] == -10.0
    assert diag["improvement_gen30_to_40"] == 0.0
    # best -10.0 first reached at generation 29; final generation is 40 -> 11 generations since
    assert diag["generations_since_last_improvement"] == 11


def test_convergence_diagnostics_missing_generation_returns_none():
    diag = _convergence_diagnostics([{"generation": 0, "best_fitness": -5.0}])
    assert diag["best_fitness_gen30"] is None
    assert diag["best_fitness_gen40"] is None
    assert diag["improvement_gen30_to_40"] is None


def _fake_ga_result(best_fitness=-761_056.27, feasible=True):
    metrics = SimulationMetrics(
        hard_constraint_violations=0, threshold_penalties=1_195_868.06, total_lending_income=220_714.86,
        total_borrowing_cost=59_584.68, fx_cost=8_791.82, transfer_cost=0.0, idle_cash=10_745_105.22,
        cash_utilization=0.9948, liquidity_ratio=1.0598, settlement_obligations_met=5,
        number_of_rejected_actions=0,
    )
    fitness_result = FitnessResult(chromosome_id="best", fitness=best_fitness, metrics=metrics, feasible=feasible)
    history = [GenerationStat(generation=g, best_fitness=-1000.0 + g, avg_fitness=-2000.0, feasible_count=10)
               for g in range(41)]
    return GAResult(best_chromosome=None, best_fitness_result=fitness_result, history=history,
                     final_population=[], final_fitness_results=[])


def test_build_sweep_row_maps_metrics_and_serializes_breaches():
    ga_result = _fake_ga_result()
    plan = CashManagementPlan(actions=[
        CashAction(ActionType.LEND, 600, CurrencyCode.INR, 781_832_072.78, source_account_id="acc_d_inr",
                   facility_id="lf_d"),
    ])
    breaches = compute_threshold_breaches(_sim_result(
        [_breach_event("acc_d_inr", CurrencyCode.INR, 4_228_627.47, 960)], {},
    ))

    row = build_sweep_row(
        seed=1, generations=40, ga_result=ga_result, plan=plan, breaches=breaches,
        final_balances={"acc_d_inr": 995_771_372.53}, wall_clock_seconds=12.3,
    )

    assert row.seed == 1
    assert row.is_existing_baseline is False
    assert row.best_fitness == ga_result.best_fitness_result.fitness
    assert row.hard_constraint_violations == 0
    assert row.settlement_obligations_met == 5
    assert row.wall_clock_seconds == 12.3
    assert row.final_balance_by_account == {"acc_d_inr": 995_771_372.53}
    assert len(row.threshold_breaches) == 1
    breach = row.threshold_breaches[0]
    assert breach["account_id"] == "acc_d_inr"
    assert breach["currency"] == "INR"
    assert len(breach["draining_actions"]) == 1
    assert breach["draining_actions"][0]["action_type"] == "LEND"
    # gen40 best_fitness (-1000+40=-960) reached only at generation 40 itself
    assert row.generations_since_last_improvement == 0


def test_build_existing_baseline_row_marks_baseline_and_leaves_unavailable_fields_empty():
    existing_summary = {
        "best_fitness": -761_056.2688961126,
        "feasible": True,
        "metrics": {
            "hard_constraint_violations": 0, "threshold_penalties": 1_195_868.06,
            "total_lending_income": 220_714.86, "total_borrowing_cost": 59_584.68,
            "fx_cost": 8_791.82, "transfer_cost": 0.0, "idle_cash": 10_745_105.22,
            "cash_utilization": 0.9948, "liquidity_ratio": 1.0598,
            "settlement_obligations_met": 5, "number_of_rejected_actions": 0,
        },
        "convergence": [{"generation": g, "best_fitness": -1000.0 + g} for g in range(41)],
    }

    row = build_existing_baseline_row(42, 40, existing_summary)

    assert row.seed == 42
    assert row.is_existing_baseline is True
    assert row.best_fitness == -761_056.2688961126
    assert row.final_balance_by_account is None
    assert row.threshold_breaches == []
    assert row.wall_clock_seconds is None
    assert row.notes is not None and "not rerun" in row.notes
    assert row.best_fitness_gen40 == -960.0


def test_save_sweep_outputs_writes_csv_and_json_with_one_row_each():
    ga_result = _fake_ga_result()
    row = build_sweep_row(
        seed=7, generations=40, ga_result=ga_result,
        plan=CashManagementPlan(),
        breaches=[], final_balances={"acc_d_inr": 1_000_000_000.0}, wall_clock_seconds=5.0,
    )
    baseline_row = build_existing_baseline_row(42, 40, {
        "best_fitness": -1.0, "feasible": True,
        "metrics": {k: 0 for k in [
            "hard_constraint_violations", "threshold_penalties", "total_lending_income",
            "total_borrowing_cost", "fx_cost", "transfer_cost", "idle_cash", "cash_utilization",
            "liquidity_ratio", "settlement_obligations_met", "number_of_rejected_actions",
        ]},
        "convergence": [{"generation": 0, "best_fitness": -1.0}],
    })

    with tempfile.TemporaryDirectory() as tmp_dir:
        save_sweep_outputs(tmp_dir, [baseline_row, row])

        with open(f"{tmp_dir}/seed_sweep.json") as f:
            data = json.load(f)
        assert len(data) == 2
        assert data[0]["seed"] == 42
        assert data[0]["is_existing_baseline"] is True
        assert data[1]["seed"] == 7

        with open(f"{tmp_dir}/seed_sweep.csv") as f:
            lines = f.read().strip().splitlines()
        assert len(lines) == 3  # header + 2 rows


def test_format_sweep_summary_includes_seed_and_baseline_markers():
    ga_result = _fake_ga_result()
    breaching_row = build_sweep_row(
        seed=3, generations=40, ga_result=ga_result, plan=CashManagementPlan(),
        breaches=compute_threshold_breaches(_sim_result(
            [_breach_event("acc_d_inr", CurrencyCode.INR, 100.0, 960)], {},
        )),
        final_balances={}, wall_clock_seconds=1.0,
    )
    clean_row = build_sweep_row(
        seed=1, generations=40, ga_result=ga_result, plan=CashManagementPlan(),
        breaches=[], final_balances={}, wall_clock_seconds=1.0,
    )
    baseline_row = build_existing_baseline_row(42, 40, {
        "best_fitness": -1.0, "feasible": True,
        "metrics": {k: 0 for k in [
            "hard_constraint_violations", "threshold_penalties", "total_lending_income",
            "total_borrowing_cost", "fx_cost", "transfer_cost", "idle_cash", "cash_utilization",
            "liquidity_ratio", "settlement_obligations_met", "number_of_rejected_actions",
        ]},
        "convergence": [{"generation": 0, "best_fitness": -1.0}],
    })

    summary = format_sweep_summary([baseline_row, clean_row, breaching_row], avg_random_baseline_fitness=-500.0)

    assert "Tier 1 Summary" in summary
    assert "existing baseline" in summary
    assert "seed 3" in summary
    assert "Tier 2" in summary
