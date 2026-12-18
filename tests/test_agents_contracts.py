import dataclasses

from src.agents.contracts import RecommendationReport, ScenarioBrief, ValidationReport


def _assert_frozen(instance, field_name, new_value):
    try:
        setattr(instance, field_name, new_value)
        assert False, f"expected FrozenInstanceError setting {field_name}"
    except dataclasses.FrozenInstanceError:
        pass


def test_scenario_brief_constructs_with_plain_summaries_and_defaults_to_empty():
    brief = ScenarioBrief(scenario_id="demo-2026")
    assert brief.scenario_id == "demo-2026"
    assert brief.accounts_summary == ()
    assert brief.obligations_summary == ()
    assert brief.projected_pressure_points == ()


def test_scenario_brief_holds_only_plain_data():
    brief = ScenarioBrief(
        scenario_id="demo-2026",
        accounts_summary=({"account_id": "acc_a_usd", "currency": "USD", "opening_balance": 0.0,
                            "min_threshold": 100_000_000.0},),
        obligations_summary=({"obligation_id": "ob_usd_1", "account_id": "acc_a_usd", "amount": 300_000_000.0},),
        projected_pressure_points=({"account_id": "acc_a_usd", "at_time": 600, "projected_shortfall": 100_000_000.0},),
    )
    for field_value in dataclasses.astuple(brief):
        assert isinstance(field_value, (str, tuple))


def test_scenario_brief_is_frozen():
    brief = ScenarioBrief(scenario_id="demo-2026")
    _assert_frozen(brief, "scenario_id", "other")


def test_validation_report_constructs_and_defaults_to_empty_collections():
    report = ValidationReport(
        feasible=True, hard_constraint_violations=0,
        obligations_met=("ob_usd_1", "ob_usd_2"), obligations_unfunded=(),
    )
    assert report.feasible is True
    assert report.hard_constraint_violations == 0
    assert report.threshold_breaches == ()
    assert report.cumulative_mechanism_flagged == ()
    assert report.no_op_actions == ()
    assert report.independent_recheck_matches_ga is True
    assert report.mismatch_details == ()
    assert report.strategy_timeline == ()  # additive, presentational, defaults empty


def test_validation_report_holds_only_plain_data():
    report = ValidationReport(
        feasible=False,
        hard_constraint_violations=1,
        obligations_met=("ob_gbp_1",),
        obligations_unfunded=("ob_usd_1",),
        threshold_breaches=({"account_id": "acc_a_usd", "currency": "USD", "total_shortfall": 5000.0},),
        cumulative_mechanism_flagged=({"account_id": "acc_d_inr", "mechanism_detected": True},),
        no_op_actions=("REPAY 100.00 GBP at t=570",),
        independent_recheck_matches_ga=False,
        mismatch_details=("feasible: GA reported True, independent recheck found False",),
    )
    assert isinstance(report.threshold_breaches[0], dict)
    assert isinstance(report.cumulative_mechanism_flagged[0], dict)
    assert all(isinstance(x, str) for x in report.no_op_actions)
    assert all(isinstance(x, str) for x in report.mismatch_details)


def test_validation_report_is_frozen():
    report = ValidationReport(feasible=True, hard_constraint_violations=0, obligations_met=(), obligations_unfunded=())
    _assert_frozen(report, "feasible", False)


def test_recommendation_report_constructs_and_is_frozen():
    rec = RecommendationReport(summary_text="All obligations settled; no risk flags.",
                                grounding_facts_used=("feasible=True", "hard_constraint_violations=0"))
    assert rec.summary_text.startswith("All obligations")
    assert rec.grounding_facts_used == ("feasible=True", "hard_constraint_violations=0")
    _assert_frozen(rec, "summary_text", "different")
