from dataclasses import asdict

from src.analytics.breach_analysis import ThresholdBreachSummary
from src.analytics.liquidity_diagnostics import classify_cumulative_drain_mechanism
from src.analytics.tier2_report import (
    _classify_inr_change,
    _history_value_at,
    _last_improvement_generation,
    build_tier2_row,
    format_tier2_summary,
    save_tier2_outputs,
)
from src.data.enums import ActionType, CurrencyCode
from src.data.generator import generate_scenario
from src.data.schemas import CashAction, CashManagementPlan, FitnessResult, SimulationMetrics
from src.data.scenario import get_account
from src.optimization.chromosome import _find_future_liquidity_gap
from src.optimization.ga_engine import GAResult, GenerationStat

SCENARIO = generate_scenario(2026)


def _breach(account_id="acc_d_inr", currency=CurrencyCode.INR, shortfall=1.0):
    return ThresholdBreachSummary(account_id=account_id, currency=currency, total_shortfall=shortfall,
                                   breach_tick_count=1, first_breach_time=960, last_breach_time=960)


def test_mechanism_detected_with_two_draining_actions_and_later_obligation():
    plan = CashManagementPlan(actions=[
        CashAction(ActionType.LEND, 600, CurrencyCode.INR, 700_000_000.0, source_account_id="acc_d_inr", facility_id="lf_d"),
        CashAction(ActionType.LEND, 660, CurrencyCode.INR, 700_000_000.0, source_account_id="acc_d_inr", facility_id="lf_d"),
    ])
    result = classify_cumulative_drain_mechanism(_breach(), plan, SCENARIO)
    assert result.drain_action_count == 2
    assert result.has_later_obligation_on_account is True  # ob_inr_1 hard_cutoff=960 > last drain time 660
    assert result.mechanism_detected is True
    assert len(result.lend_gap_checks) == 2


def test_mechanism_not_detected_with_single_draining_action():
    plan = CashManagementPlan(actions=[
        CashAction(ActionType.LEND, 600, CurrencyCode.INR, 700_000_000.0, source_account_id="acc_d_inr", facility_id="lf_d"),
    ])
    result = classify_cumulative_drain_mechanism(_breach(), plan, SCENARIO)
    assert result.drain_action_count == 1
    assert result.mechanism_detected is False


def test_mechanism_not_detected_when_no_obligation_follows_the_drains():
    # Both drains happen strictly AFTER every obligation's hard_cutoff on this account.
    plan = CashManagementPlan(actions=[
        CashAction(ActionType.LEND, 1000, CurrencyCode.INR, 100_000_000.0, source_account_id="acc_d_inr", facility_id="lf_d"),
        CashAction(ActionType.LEND, 1010, CurrencyCode.INR, 100_000_000.0, source_account_id="acc_d_inr", facility_id="lf_d"),
    ])
    result = classify_cumulative_drain_mechanism(_breach(), plan, SCENARIO)
    assert result.drain_action_count == 2
    assert result.has_later_obligation_on_account is False
    assert result.mechanism_detected is False


def test_lend_gap_checks_only_cover_lend_and_match_the_reused_gap_function():
    account = get_account(SCENARIO, "acc_d_inr")
    plan = CashManagementPlan(actions=[
        CashAction(ActionType.LEND, 600, CurrencyCode.INR, 700_000_000.0, source_account_id="acc_d_inr", facility_id="lf_d"),
        CashAction(ActionType.FX_CONVERT, 630, CurrencyCode.INR, 1_400_000_000.0, source_account_id="acc_d_inr",
                   dest_account_id="acc_a_usd"),
    ])
    result = classify_cumulative_drain_mechanism(_breach(), plan, SCENARIO)
    expected_need_time, expected_gap = _find_future_liquidity_gap(SCENARIO, account, 600, 700_000_000.0)

    assert result.drain_action_count == 2  # LEND + FX_CONVERT both count as drainers
    assert len(result.lend_gap_checks) == 1  # but only the LEND gets an individual gap check
    assert result.lend_gap_checks[0]["gap"] == expected_gap
    assert result.lend_gap_checks[0]["need_time"] == expected_need_time


def test_last_improvement_generation_finds_the_true_final_step():
    history = ([GenerationStat(g, -100.0, -200.0, 5) for g in range(30)]
               + [GenerationStat(30, -50.0, -200.0, 5)]
               + [GenerationStat(g, -50.0, -200.0, 5) for g in range(31, 80)])
    assert _last_improvement_generation(history) == 30


def test_history_value_at_returns_none_for_missing_generation():
    history = [GenerationStat(0, -5.0, -5.0, 1)]
    assert _history_value_at(history, 0) == -5.0
    assert _history_value_at(history, 40) is None


def test_classify_inr_change_covers_all_categories():
    assert _classify_inr_change(None, None) == "none_in_either"
    assert _classify_inr_change(1_000_000.0, None) == "disappeared"
    assert _classify_inr_change(None, 1_000_000.0) == "appeared"
    assert _classify_inr_change(10_000_000.0, 2_000_000.0) == "decreased"
    assert _classify_inr_change(2_000_000.0, 10_000_000.0) == "increased"
    assert _classify_inr_change(10_000_000.0, 10_100_000.0) == "unchanged"


def _fake_ga_result(gen40_value=-2_000_000.0, gen80_value=-800_000.0, last_improvement_gen=80):
    metrics = SimulationMetrics(hard_constraint_violations=0, threshold_penalties=500_000.0)
    fitness_result = FitnessResult(chromosome_id="best", fitness=gen80_value, metrics=metrics, feasible=True)
    history = [GenerationStat(g, gen40_value, -3_000_000.0, 10) for g in range(41)]
    history += [
        GenerationStat(g, gen40_value if g < last_improvement_gen else gen80_value, -3_000_000.0, 10)
        for g in range(41, 81)
    ]
    return GAResult(best_chromosome=None, best_fitness_result=fitness_result, history=history,
                     final_population=[], final_fitness_results=[])


def test_build_tier2_row_flags_gen40_tier1_match_and_inr_change():
    ga_result = _fake_ga_result(gen40_value=-2_000_000.0, gen80_value=-2_000_000.0, last_improvement_gen=80)
    plan = CashManagementPlan()
    breaches = [_breach(shortfall=1_000_000.0)]
    tier1_row = {"best_fitness": -2_000_000.0, "threshold_penalties": 900_000.0,
                 "threshold_breaches": [{"account_id": "acc_d_inr", "total_shortfall": 4_000_000.0}]}

    row = build_tier2_row(
        seed=7, is_affected_seed=True, ga_result=ga_result, plan=plan, scenario=SCENARIO,
        breaches=breaches, final_balances={"acc_d_inr": 1.0}, wall_clock_seconds=1.0, tier1_row=tier1_row,
    )

    assert row.best_fitness_gen40 == -2_000_000.0
    assert row.gen40_matches_tier1_exactly is True
    assert row.tier1_inr_shortfall == 4_000_000.0
    assert row.tier2_inr_shortfall == 1_000_000.0
    assert row.inr_breach_change == "decreased"


def test_build_tier2_row_handles_no_tier1_comparison_row():
    ga_result = _fake_ga_result()
    row = build_tier2_row(
        seed=3, is_affected_seed=False, ga_result=ga_result, plan=CashManagementPlan(), scenario=SCENARIO,
        breaches=[], final_balances={}, wall_clock_seconds=1.0, tier1_row=None,
    )
    assert row.tier1_best_fitness is None
    assert row.gen40_matches_tier1_exactly is None
    assert row.inr_breach_change == "none_in_either"


def test_save_and_format_tier2_outputs_do_not_crash_and_write_expected_row_count():
    import tempfile
    ga_result = _fake_ga_result()
    row = build_tier2_row(
        seed=13, is_affected_seed=False, ga_result=ga_result, plan=CashManagementPlan(), scenario=SCENARIO,
        breaches=[], final_balances={"acc_a_usd": 1.0}, wall_clock_seconds=2.0, tier1_row=None,
    )
    with tempfile.TemporaryDirectory() as tmp_dir:
        save_tier2_outputs(tmp_dir, [row])
        import json
        with open(f"{tmp_dir}/tier2_80gen.json") as f:
            data = json.load(f)
        assert len(data) == 1
        with open(f"{tmp_dir}/tier2_80gen.csv") as f:
            lines = f.read().strip().splitlines()
        assert len(lines) == 2  # header + 1 row

    summary = format_tier2_summary([row])
    assert "Tier 2" in summary
    assert "seed 13" in summary
