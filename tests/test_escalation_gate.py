"""Tests for the deterministic Escalation / Human-in-the-Loop gate
(src/agents/escalation_gate.py).

The gate is a pure function of (SimulationMetrics, ValidationReport, RiskGateConfig).
These tests feed it synthetic-but-realistic inputs -- no GA, no simulator -- and assert
the status, precedence, reason retention, and determinism. Orchestrator wiring
(CLEAR/WARNING -> explain runs; ESCALATE/CRITICAL -> explain withheld) is covered in
tests/test_orchestrator.py.
"""

import dataclasses

from src.agents.contracts import EscalationDecision, ValidationReport
from src.agents.escalation_gate import POLICY_VERSION, evaluate_escalation
from src.data.enums import EscalationStatus
from src.data.schemas import RiskGateConfig, SimulationMetrics

# --------------------------------------------------------------------------- #
# builders
# --------------------------------------------------------------------------- #


def _metrics(**kw) -> SimulationMetrics:
    """SimulationMetrics with everything at its zero default unless overridden."""
    return SimulationMetrics(**kw)


def _vr(**kw) -> ValidationReport:
    base = dict(
        feasible=True,
        hard_constraint_violations=0,
        obligations_met=("ob_a", "ob_b", "ob_c", "ob_d", "ob_e"),
        obligations_unfunded=(),
    )
    base.update(kw)
    return ValidationReport(**base)


def _cp_row(peak, limit, breached=False, bank_id="bank_b"):
    return {"bank_id": bank_id, "peak_exposure": float(peak), "limit": float(limit), "breached": bool(breached)}


def _bu_row(util, facility_id="bf_b"):
    return {"facility_id": facility_id, "bank_id": "bank_b", "currency": "USD",
            "peak_drawn": 0.0, "max_amount": 0.0, "max_intraday_draw": None,
            "binding_cap": 0.0, "utilization_pct": float(util)}


def _dl_row(slack, fed=True, obligation_id="ob_a"):
    return {"obligation_id": obligation_id, "account_id": "acc_a_usd", "settle_time": 600,
            "effective_release_deadline": 600 + slack, "slack_minutes": slack,
            "fed_by_deferred_credit": bool(fed)}


def _healthy_metrics():
    # positive financing P&L, no penalties, nothing rejected
    return _metrics(total_lending_income=220_000.0, total_borrowing_cost=55_000.0,
                    fx_cost=8_000.0, settlement_obligations_met=5)


# --------------------------------------------------------------------------- #
# CLEAR
# --------------------------------------------------------------------------- #


def test_healthy_strategy_is_clear():
    d = evaluate_escalation(_healthy_metrics(), _vr())
    assert d.status is EscalationStatus.CLEAR
    assert d.requires_human_review is False
    assert d.triggered_rules == ()
    assert d.reasons == () and d.warnings == ()
    assert d.risk_score == 0
    assert d.policy_version == POLICY_VERSION


def test_normal_financing_and_fx_costs_alone_do_not_escalate():
    d = evaluate_escalation(
        _metrics(total_lending_income=225_000.0, total_borrowing_cost=60_000.0,
                 fx_cost=8_200.0, transfer_cost=3_200.0, number_of_borrow_operations=2,
                 number_of_fx_conversions=1, settlement_obligations_met=5),
        _vr(),
    )
    assert d.status is EscalationStatus.CLEAR


def test_small_threshold_penalty_below_baseline_is_clear():
    d = evaluate_escalation(_metrics(threshold_penalties=200_000.0, total_lending_income=100_000.0), _vr())
    assert d.status is EscalationStatus.CLEAR


def test_using_most_of_a_facility_but_below_warning_is_clear():
    d = evaluate_escalation(_healthy_metrics(), _vr(borrowing_utilization=(_bu_row(0.85),)))
    assert d.status is EscalationStatus.CLEAR  # 85% < warning 90%


def test_deferred_credit_with_generous_slack_does_not_flag():
    d = evaluate_escalation(_healthy_metrics(), _vr(deadline_pressure=(_dl_row(60),)))
    assert d.status is EscalationStatus.CLEAR
    assert "DEFERRED_FUNDS_NEAR_DEADLINE" not in d.triggered_rules
    assert "DEFERRED_FUNDS_APPROACHING_DEADLINE" not in d.triggered_rules


# --------------------------------------------------------------------------- #
# WARNING
# --------------------------------------------------------------------------- #


def test_threshold_penalty_above_warning_is_a_warning():
    d = evaluate_escalation(_metrics(threshold_penalties=900_000.0, total_lending_income=100_000.0), _vr())
    assert d.status is EscalationStatus.WARNING
    assert d.requires_human_review is False
    assert d.triggered_rules == ("THRESHOLD_PENALTY_ABOVE_BASELINE",)
    assert len(d.warnings) == 1 and d.reasons == ()


def test_small_liquidity_dip_is_a_warning():
    cfg = RiskGateConfig(warning_liquidity_buffer=-1_000_000.0, escalation_liquidity_buffer=-10_000_000.0)
    d = evaluate_escalation(_metrics(minimum_cash_buffer=-3_000_000.0, total_lending_income=100_000.0), _vr(), cfg)
    assert d.status is EscalationStatus.WARNING
    assert d.triggered_rules == ("LIQUIDITY_BELOW_WARNING_BUFFER",)


def test_counterparty_utilization_near_limit_is_a_warning():
    d = evaluate_escalation(_healthy_metrics(), _vr(counterparty_exposure_flagged=(_cp_row(85, 100),)))
    assert d.status is EscalationStatus.WARNING
    assert d.triggered_rules == ("COUNTERPARTY_UTILIZATION_HIGH",)


def test_borrow_utilization_high_but_within_limits_is_a_warning():
    d = evaluate_escalation(_healthy_metrics(), _vr(borrowing_utilization=(_bu_row(0.93),)))
    assert d.status is EscalationStatus.WARNING
    assert d.triggered_rules == ("BORROW_UTILIZATION_HIGH",)


def test_one_ordinary_rejected_action_is_at_most_a_warning_and_never_promotes():
    d = evaluate_escalation(_metrics(number_of_rejected_actions=1, total_lending_income=100_000.0), _vr())
    assert d.status is EscalationStatus.WARNING
    assert d.triggered_rules == ("NON_CRITICAL_REJECTED_ACTIONS",)
    # a single no-op, even alongside two other warnings, must not tip MULTIPLE_SOFT_RISKS
    d2 = evaluate_escalation(
        _metrics(number_of_rejected_actions=1, threshold_penalties=900_000.0, total_lending_income=100_000.0),
        _vr(borrowing_utilization=(_bu_row(0.93),)),
    )
    assert d2.status is EscalationStatus.WARNING  # 2 promoting warnings + 1 non-promoting
    assert "MULTIPLE_SOFT_RISKS" not in d2.triggered_rules


def test_deferred_credit_with_16_to_45_min_slack_is_a_warning():
    d = evaluate_escalation(_healthy_metrics(), _vr(deadline_pressure=(_dl_row(30),)))
    assert d.status is EscalationStatus.WARNING
    assert d.triggered_rules == ("DEFERRED_FUNDS_APPROACHING_DEADLINE",)


def test_processing_delay_penalty_impact_is_a_warning():
    d = evaluate_escalation(
        _metrics(threshold_penalties=700_000.0, total_lending_income=100_000.0),
        _vr(deferred_credits=({"kind": "BORROW_DRAWDOWN"},)),
    )
    assert d.status is EscalationStatus.WARNING
    assert "PROCESSING_DELAY_PENALTY_IMPACT" in d.triggered_rules


# --------------------------------------------------------------------------- #
# ESCALATE
# --------------------------------------------------------------------------- #


def test_negative_economic_outcome_escalates():
    d = evaluate_escalation(_metrics(total_lending_income=10_000.0, total_borrowing_cost=200_000.0), _vr())
    assert d.status is EscalationStatus.ESCALATE
    assert d.requires_human_review is True
    assert "NEGATIVE_ECONOMIC_OUTCOME" in d.triggered_rules
    assert any("economic outcome" in r for r in d.reasons)


def test_excessive_rejected_actions_escalates():
    d = evaluate_escalation(_metrics(number_of_rejected_actions=9, total_lending_income=100_000.0), _vr())
    assert d.status is EscalationStatus.ESCALATE
    assert "EXCESSIVE_REJECTED_ACTIONS" in d.triggered_rules


def test_realism_limit_rejection_is_critical_action_rejected_by_default():
    d = evaluate_escalation(
        _metrics(number_of_rejected_actions=1, total_lending_income=100_000.0),
        _vr(realism_notional_rejections=("BORROW 200,000,000.00 rejected (intraday_draw_limit_exceeded) at t=525",)),
    )
    assert d.status is EscalationStatus.ESCALATE
    assert "CRITICAL_ACTION_REJECTED" in d.triggered_rules


def test_counterparty_utilization_at_escalation_threshold_escalates():
    d = evaluate_escalation(_healthy_metrics(), _vr(counterparty_exposure_flagged=(_cp_row(96, 100),)))
    assert d.status is EscalationStatus.ESCALATE
    assert "HIGH_COUNTERPARTY_UTILIZATION" in d.triggered_rules


def test_borrow_utilization_escalation_is_configurable():
    cfg = RiskGateConfig(warning_borrow_utilization=0.70, escalation_borrow_utilization=0.90)
    d = evaluate_escalation(_healthy_metrics(), _vr(borrowing_utilization=(_bu_row(0.95),)), cfg)
    assert d.status is EscalationStatus.ESCALATE
    assert "HIGH_BORROW_UTILIZATION" in d.triggered_rules


def test_deferred_funds_with_0_to_15_min_slack_escalates():
    for slack in (0, 5, 15):
        d = evaluate_escalation(_healthy_metrics(), _vr(deadline_pressure=(_dl_row(slack),)))
        assert d.status is EscalationStatus.ESCALATE, slack
        assert "DEFERRED_FUNDS_NEAR_DEADLINE" in d.triggered_rules


def test_deferred_funds_near_deadline_only_counts_when_fed_by_deferred_credit():
    d = evaluate_escalation(_healthy_metrics(), _vr(deadline_pressure=(_dl_row(5, fed=False),)))
    assert d.status is EscalationStatus.CLEAR


def test_material_threshold_breach_escalates():
    d = evaluate_escalation(_metrics(threshold_penalties=6_000_000.0, total_lending_income=100_000.0), _vr())
    assert d.status is EscalationStatus.ESCALATE
    assert "MATERIAL_OR_REPEATED_THRESHOLD_BREACH" in d.triggered_rules


def test_multiple_independent_warnings_promote_to_escalate_and_stay_visible():
    cfg = RiskGateConfig(warning_liquidity_buffer=-1_000_000.0, escalation_liquidity_buffer=-10_000_000.0)
    d = evaluate_escalation(
        _metrics(threshold_penalties=900_000.0, minimum_cash_buffer=-3_000_000.0, total_lending_income=100_000.0),
        _vr(borrowing_utilization=(_bu_row(0.93),), counterparty_exposure_flagged=(_cp_row(85, 100),)),
        cfg,
    )
    assert d.status is EscalationStatus.ESCALATE
    assert d.requires_human_review is True
    assert "MULTIPLE_SOFT_RISKS" in d.triggered_rules
    for rid in ("THRESHOLD_PENALTY_ABOVE_BASELINE", "LIQUIDITY_BELOW_WARNING_BUFFER",
                "BORROW_UTILIZATION_HIGH", "COUNTERPARTY_UTILIZATION_HIGH"):
        assert rid in d.triggered_rules
    assert len(d.warnings) == 4               # every underlying WARNING message retained
    assert any("MULTIPLE_SOFT_RISKS" in r for r in d.reasons)


# --------------------------------------------------------------------------- #
# CRITICAL
# --------------------------------------------------------------------------- #


def test_hard_constraint_violation_is_critical():
    d = evaluate_escalation(_metrics(hard_constraint_violations=1), _vr(hard_constraint_violations=1))
    assert d.status is EscalationStatus.CRITICAL
    assert "HARD_CONSTRAINT_VIOLATION" in d.triggered_rules


def test_unfunded_obligation_is_critical():
    d = evaluate_escalation(_metrics(unfunded_obligations=1), _vr(obligations_unfunded=("ob_x",)))
    assert d.status is EscalationStatus.CRITICAL
    assert "UNFUNDED_OBLIGATION" in d.triggered_rules


def test_infeasible_solution_is_critical():
    d = evaluate_escalation(_metrics(), _vr(feasible=False))
    assert d.status is EscalationStatus.CRITICAL
    assert "INFEASIBLE_SOLUTION" in d.triggered_rules


def test_validation_mismatch_is_critical_and_carries_the_detail():
    d = evaluate_escalation(
        _metrics(),
        _vr(independent_recheck_matches_ga=False, mismatch_details=("fitness: GA reported 1.0, recheck 2.0",)),
    )
    assert d.status is EscalationStatus.CRITICAL
    assert "VALIDATION_MISMATCH" in d.triggered_rules
    assert any("does not match the GA result" in r and "1.0" in r for r in d.reasons)


def test_rail_cutoff_execution_failure_is_critical():
    d = evaluate_escalation(_metrics(), _vr(rail_cutoff_violations=("ob_gbp_1",)))
    assert d.status is EscalationStatus.CRITICAL
    assert "RAIL_CUTOFF_EXECUTION_FAILURE" in d.triggered_rules


def test_counterparty_limit_breach_is_critical():
    d = evaluate_escalation(_healthy_metrics(), _vr(counterparty_exposure_flagged=(_cp_row(210, 180, breached=True),)))
    assert d.status is EscalationStatus.CRITICAL
    assert "COUNTERPARTY_LIMIT_BREACHED" in d.triggered_rules


def test_severe_liquidity_shortfall_is_critical():
    d = evaluate_escalation(_metrics(liquidity_shortfall=25_000_000.0), _vr())
    assert d.status is EscalationStatus.CRITICAL
    assert "SEVERE_LIQUIDITY_SHORTFALL" in d.triggered_rules


def test_severe_economic_loss_is_critical():
    d = evaluate_escalation(_metrics(total_borrowing_cost=2_000_000.0), _vr())
    assert d.status is EscalationStatus.CRITICAL
    assert "CRITICAL_ECONOMIC_LOSS" in d.triggered_rules
    assert "NEGATIVE_ECONOMIC_OUTCOME" in d.triggered_rules  # lower-severity rule ID still retained


def test_negative_settlement_slack_is_critical():
    d = evaluate_escalation(_healthy_metrics(), _vr(deadline_pressure=(_dl_row(-5),)))
    assert d.status is EscalationStatus.CRITICAL
    assert "NEGATIVE_SETTLEMENT_SLACK" in d.triggered_rules


# --------------------------------------------------------------------------- #
# precedence / retention / determinism
# --------------------------------------------------------------------------- #


def test_highest_severity_wins_and_all_lower_rules_stay_visible():
    cfg = RiskGateConfig(warning_liquidity_buffer=-1_000_000.0, escalation_liquidity_buffer=-10_000_000.0)
    d = evaluate_escalation(
        _metrics(hard_constraint_violations=1,          # CRITICAL
                 total_lending_income=10_000.0, total_borrowing_cost=200_000.0,  # ESCALATE (neg econ)
                 threshold_penalties=900_000.0,          # WARNING
                 minimum_cash_buffer=-3_000_000.0),      # WARNING
        _vr(hard_constraint_violations=1),
        cfg,
    )
    assert d.status is EscalationStatus.CRITICAL
    assert d.requires_human_review is True
    assert {"HARD_CONSTRAINT_VIOLATION", "NEGATIVE_ECONOMIC_OUTCOME",
            "THRESHOLD_PENALTY_ABOVE_BASELINE", "LIQUIDITY_BELOW_WARNING_BUFFER"} <= set(d.triggered_rules)
    assert any("hard constraint" in r for r in d.reasons)
    assert any("economic outcome" in r for r in d.reasons)   # ESCALATE reason retained under CRITICAL
    assert len(d.warnings) == 2                               # WARNING messages kept separately


def test_warnings_and_reasons_are_kept_separate():
    d = evaluate_escalation(
        _metrics(total_lending_income=10_000.0, total_borrowing_cost=200_000.0, threshold_penalties=900_000.0),
        _vr(),
    )
    assert d.status is EscalationStatus.ESCALATE
    assert all("economic outcome" not in w for w in d.warnings)
    assert all("threshold penalties" not in r for r in d.reasons)


def test_identical_inputs_produce_an_equal_decision():
    m, v = _healthy_metrics(), _vr(borrowing_utilization=(_bu_row(0.93),))
    a = evaluate_escalation(m, v)
    b = evaluate_escalation(m, v)
    assert a == b
    assert a.evidence == b.evidence
    assert dataclasses.asdict(a) == dataclasses.asdict(b)


def test_decision_is_frozen_plain_data():
    d = evaluate_escalation(_healthy_metrics(), _vr())
    try:
        d.status = EscalationStatus.CRITICAL  # type: ignore[misc]
        assert False, "EscalationDecision must be frozen"
    except dataclasses.FrozenInstanceError:
        pass
    assert isinstance(d.reasons, tuple) and isinstance(d.warnings, tuple)
    assert isinstance(d.triggered_rules, tuple) and isinstance(d.evidence, dict)


def test_risk_score_is_informational_not_the_decision():
    # a single CRITICAL rule (score 100) vs three WARNINGs promoted to ESCALATE:
    crit = evaluate_escalation(_metrics(hard_constraint_violations=1), _vr(hard_constraint_violations=1))
    cfg = RiskGateConfig(warning_liquidity_buffer=-1_000_000.0, escalation_liquidity_buffer=-10_000_000.0)
    esc = evaluate_escalation(
        _metrics(threshold_penalties=900_000.0, minimum_cash_buffer=-3_000_000.0, total_lending_income=100_000.0),
        _vr(borrowing_utilization=(_bu_row(0.93),), counterparty_exposure_flagged=(_cp_row(85, 100),)),
        cfg,
    )
    assert crit.status is EscalationStatus.CRITICAL and esc.status is EscalationStatus.ESCALATE
    # status is decided by severity, not by which has the larger risk_score
    assert crit.status.rank > esc.status.rank


def test_escalation_status_severity_ordering():
    order = [EscalationStatus.CLEAR, EscalationStatus.WARNING,
             EscalationStatus.ESCALATE, EscalationStatus.CRITICAL]
    assert [s.rank for s in order] == [0, 1, 2, 3]
    assert EscalationStatus.worst_of([]) is EscalationStatus.CLEAR
    assert EscalationStatus.worst_of(order) is EscalationStatus.CRITICAL
    assert EscalationStatus.worst_of([EscalationStatus.WARNING, EscalationStatus.ESCALATE]) is EscalationStatus.ESCALATE


def test_gate_has_no_llm_rng_clock_or_simulation_dependency():
    import inspect

    import src.agents.escalation_gate as gate

    src = inspect.getsource(gate)
    for forbidden in ("import random", "import time", "import datetime", "from datetime",
                      "llm_client", "explanation_agent", "run_simulation", "run_ga",
                      "QwenClient", "ollama"):
        assert forbidden not in src, forbidden
