"""Deterministic Escalation / Human-in-the-Loop (HITL) gate.

Runs AFTER the Validation & Risk Agent has independently re-decoded and re-simulated the
GA winner (src/agents/validation_risk_agent.py). Decides whether the validated strategy
is safe enough for automatic downstream processing, or whether a human must review it
first.

Guarantees / non-goals (enforced by construction):
  * PURE + DETERMINISTIC: a function of (SimulationMetrics, ValidationReport,
    RiskGateConfig) only. No RNG, no clock, no I/O, no LLM, no optimization, no
    simulation, no mutation of any argument. Identical inputs -> equal EscalationDecision.
  * It does NOT re-optimize, re-simulate, or re-derive feasibility -- it consumes the
    already-produced deterministic outputs and the realism diagnostics computed by the
    validator's own re-simulation.
  * Qwen / the explanation agent is never consulted here and never influences the status.

Design: a single Evidence bundle is built once (`_build_evidence`), then a flat,
declarative rule table (`_RULES`) is evaluated against it. Each rule has a stable id, a
severity, a deterministic predicate, and a human-readable message. The final status is
the maximum severity over all fired rules (CLEAR when none), with one compound
promotion: if `>= cfg.max_simultaneous_warnings` distinct WARNING rules fire, the
overall result is promoted to ESCALATE while every underlying WARNING stays visible.

`requires_human_review` is True iff status is ESCALATE or CRITICAL. The orchestrator
withholds the downstream explanation call in exactly that case.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from src.agents.contracts import EscalationDecision, ValidationReport
from src.analytics.realism_diagnostics import economic_outcome
from src.data.enums import EscalationStatus
from src.data.schemas import RiskGateConfig, SimulationMetrics

POLICY_VERSION = "1"

# WARNING rules that are pure noise-level signals and must NOT contribute to the
# MULTIPLE_SOFT_RISKS -> ESCALATE promotion (they are still recorded in `warnings` and
# `triggered_rules`). A single harmless no-op action, per the spec, is not a soft risk.
_NON_PROMOTING_WARNINGS = frozenset({"NON_CRITICAL_REJECTED_ACTIONS"})

_CLEAR = EscalationStatus.CLEAR
_WARNING = EscalationStatus.WARNING
_ESCALATE = EscalationStatus.ESCALATE
_CRITICAL = EscalationStatus.CRITICAL


# --------------------------------------------------------------------------- #
# Evidence bundle -- built ONCE, then every rule reads from it (no duplicated maths)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Evidence:
    # -- from ValidationReport (the independently reproduced verdict) --
    independent_recheck_matches_ga: bool
    feasible: bool
    hard_constraint_violations: int
    obligations_unfunded: tuple
    obligations_settled: tuple
    mismatch_details: tuple
    rail_cutoff_violations: tuple
    threshold_breaches: tuple
    # -- from SimulationMetrics --
    economic_outcome: float
    threshold_penalties: float
    liquidity_shortfall: float
    minimum_cash_buffer: float
    number_of_rejected_actions: int
    settlement_obligations_met: int
    unfunded_obligations: int
    # -- realism diagnostics (derived by the validator's own re-simulation) --
    deferred_credit_count: int
    realism_notional_rejections: tuple
    critical_rejected_actions: int
    non_critical_rejected_actions: int
    counterparty_rows: tuple
    counterparty_max_utilization: float
    counterparty_breached: bool
    borrow_rows: tuple
    borrow_max_utilization: float
    deadline_rows: tuple
    max_breach_shortfall: float
    max_breach_ticks: int
    min_settlement_slack: Optional[int]


def _build_evidence(
    metrics: SimulationMetrics, validation_report: ValidationReport, cfg: RiskGateConfig
) -> Evidence:
    vr = validation_report

    cp_rows = tuple(
        {**r, "utilization": (r["peak_exposure"] / r["limit"]) if r.get("limit") else 0.0}
        for r in vr.counterparty_exposure_flagged
    )
    cp_max = max((r["utilization"] for r in cp_rows), default=0.0)
    cp_breached = any(bool(r.get("breached")) for r in cp_rows)

    bu_rows = tuple(vr.borrowing_utilization)
    bu_max = max((r.get("utilization_pct", 0.0) for r in bu_rows), default=0.0)

    dl_rows = tuple(vr.deadline_pressure)
    min_slack = min((r["slack_minutes"] for r in dl_rows), default=None)

    n_critical_rej = (
        len(vr.realism_notional_rejections) if cfg.treat_realism_rejections_as_critical else 0
    )
    n_noncritical_rej = max(
        0, metrics.number_of_rejected_actions - len(vr.realism_notional_rejections)
    )

    max_short = max((b.get("total_shortfall", 0.0) for b in vr.threshold_breaches), default=0.0)
    max_ticks = max((b.get("breach_tick_count", 0) for b in vr.threshold_breaches), default=0)

    return Evidence(
        independent_recheck_matches_ga=vr.independent_recheck_matches_ga,
        feasible=vr.feasible,
        hard_constraint_violations=max(vr.hard_constraint_violations, metrics.hard_constraint_violations),
        obligations_unfunded=tuple(vr.obligations_unfunded),
        obligations_settled=tuple(vr.obligations_met),
        mismatch_details=tuple(vr.mismatch_details),
        rail_cutoff_violations=tuple(vr.rail_cutoff_violations),
        threshold_breaches=tuple(vr.threshold_breaches),
        economic_outcome=economic_outcome(metrics, cfg.include_penalties_in_economic_outcome),
        threshold_penalties=metrics.threshold_penalties,
        liquidity_shortfall=metrics.liquidity_shortfall,
        minimum_cash_buffer=metrics.minimum_cash_buffer,
        number_of_rejected_actions=metrics.number_of_rejected_actions,
        settlement_obligations_met=metrics.settlement_obligations_met,
        unfunded_obligations=metrics.unfunded_obligations,
        deferred_credit_count=len(vr.deferred_credits),
        realism_notional_rejections=tuple(vr.realism_notional_rejections),
        critical_rejected_actions=n_critical_rej,
        non_critical_rejected_actions=n_noncritical_rej,
        counterparty_rows=cp_rows,
        counterparty_max_utilization=cp_max,
        counterparty_breached=cp_breached,
        borrow_rows=bu_rows,
        borrow_max_utilization=bu_max,
        deadline_rows=dl_rows,
        max_breach_shortfall=max_short,
        max_breach_ticks=max_ticks,
        min_settlement_slack=min_slack,
    )


# --------------------------------------------------------------------------- #
# Declarative rule table.  (rule_id, severity, predicate(ev, cfg), message(ev, cfg))
# Every predicate is a pure boolean over Evidence + RiskGateConfig.
# --------------------------------------------------------------------------- #

Rule = tuple  # (str, EscalationStatus, Callable[[Evidence, RiskGateConfig], bool], Callable[[Evidence, RiskGateConfig], str])


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def _near_deadline_rows(ev: Evidence, cfg: RiskGateConfig):
    return [
        r for r in ev.deadline_rows
        if r.get("fed_by_deferred_credit")
        and 0 <= r["slack_minutes"] <= cfg.escalation_deadline_pressure_minutes
    ]


def _approaching_deadline_rows(ev: Evidence, cfg: RiskGateConfig):
    return [
        r for r in ev.deadline_rows
        if r.get("fed_by_deferred_credit")
        and cfg.escalation_deadline_pressure_minutes < r["slack_minutes"] <= cfg.warning_deadline_pressure_minutes
    ]


_RULES: tuple = (
    # ---------------- CRITICAL ---------------- #
    ("VALIDATION_MISMATCH", _CRITICAL,
     lambda ev, cfg: not ev.independent_recheck_matches_ga,
     lambda ev, cfg: "Validation & Risk Agent's independent re-simulation does not match the GA result: "
                     + ("; ".join(ev.mismatch_details) or "recheck flagged a mismatch")),
    ("HARD_CONSTRAINT_VIOLATION", _CRITICAL,
     lambda ev, cfg: ev.hard_constraint_violations > 0,
     lambda ev, cfg: f"{ev.hard_constraint_violations} hard constraint violation(s) in the validated strategy"),
    ("INFEASIBLE_SOLUTION", _CRITICAL,
     lambda ev, cfg: not ev.feasible,
     lambda ev, cfg: "Validation report marks the strategy INFEASIBLE"),
    ("UNFUNDED_OBLIGATION", _CRITICAL,
     lambda ev, cfg: len(ev.obligations_unfunded) > 0 or ev.unfunded_obligations > 0,
     lambda ev, cfg: f"obligation(s) unfunded at cutoff: {list(ev.obligations_unfunded) or ev.unfunded_obligations}"),
    ("RAIL_CUTOFF_EXECUTION_FAILURE", _CRITICAL,
     lambda ev, cfg: len(ev.rail_cutoff_violations) > 0,
     lambda ev, cfg: f"payment-rail cutoff caused a settlement failure: {list(ev.rail_cutoff_violations)}"),
    ("COUNTERPARTY_LIMIT_BREACHED", _CRITICAL,
     lambda ev, cfg: ev.counterparty_breached,
     lambda ev, cfg: "counterparty exposure exceeded its configured limit: "
                     + ", ".join(f"{r['bank_id']} peak {r['peak_exposure']:,.0f} > {r['limit']:,.0f}"
                                 for r in ev.counterparty_rows if r.get("breached"))),
    ("SEVERE_LIQUIDITY_SHORTFALL", _CRITICAL,
     lambda ev, cfg: ev.liquidity_shortfall > cfg.critical_liquidity_shortfall,
     lambda ev, cfg: f"aggregate liquidity shortfall {ev.liquidity_shortfall:,.2f} exceeds critical "
                     f"threshold {cfg.critical_liquidity_shortfall:,.2f}"),
    ("CRITICAL_ECONOMIC_LOSS", _CRITICAL,
     lambda ev, cfg: ev.economic_outcome < cfg.critical_loss_threshold,
     lambda ev, cfg: f"aggregate economic outcome {ev.economic_outcome:,.2f} is below the critical-loss "
                     f"threshold {cfg.critical_loss_threshold:,.2f}"),
    ("NEGATIVE_SETTLEMENT_SLACK", _CRITICAL,
     lambda ev, cfg: ev.min_settlement_slack is not None and ev.min_settlement_slack < 0,
     lambda ev, cfg: f"an obligation settled AFTER its effective release deadline "
                     f"(min slack {ev.min_settlement_slack} min)"),

    # ---------------- ESCALATE ---------------- #
    ("NEGATIVE_ECONOMIC_OUTCOME", _ESCALATE,
     lambda ev, cfg: ev.economic_outcome < cfg.escalation_loss_threshold,
     lambda ev, cfg: f"aggregate economic outcome {ev.economic_outcome:,.2f} is below the escalation-loss "
                     f"threshold {cfg.escalation_loss_threshold:,.2f}"),
    ("EXCESSIVE_REJECTED_ACTIONS", _ESCALATE,
     lambda ev, cfg: ev.number_of_rejected_actions > cfg.max_allowed_rejected_actions,
     lambda ev, cfg: f"{ev.number_of_rejected_actions} rejected/no-op actions exceed the tolerance of "
                     f"{cfg.max_allowed_rejected_actions}"),
    ("CRITICAL_ACTION_REJECTED", _ESCALATE,
     lambda ev, cfg: ev.critical_rejected_actions > cfg.max_allowed_critical_rejections,
     lambda ev, cfg: f"{ev.critical_rejected_actions} realism-limit rejection(s) (draw/exposure/FX-notional) "
                     f"exceed the allowed {cfg.max_allowed_critical_rejections}: "
                     + "; ".join(ev.realism_notional_rejections)),
    ("LIQUIDITY_BELOW_SAFETY_BUFFER", _ESCALATE,
     lambda ev, cfg: ev.minimum_cash_buffer < cfg.escalation_liquidity_buffer,
     lambda ev, cfg: f"minimum intraday cash buffer {ev.minimum_cash_buffer:,.2f} is below the escalation "
                     f"buffer {cfg.escalation_liquidity_buffer:,.2f}"),
    ("HIGH_COUNTERPARTY_UTILIZATION", _ESCALATE,
     lambda ev, cfg: ev.counterparty_max_utilization >= cfg.escalation_counterparty_utilization,
     lambda ev, cfg: f"counterparty exposure reached {_pct(ev.counterparty_max_utilization)} of a configured "
                     f"limit (escalation at {_pct(cfg.escalation_counterparty_utilization)})"),
    ("HIGH_BORROW_UTILIZATION", _ESCALATE,
     lambda ev, cfg: ev.borrow_max_utilization > cfg.escalation_borrow_utilization,
     lambda ev, cfg: f"borrowing-facility utilization reached {_pct(ev.borrow_max_utilization)} of its binding "
                     f"cap (escalation above {_pct(cfg.escalation_borrow_utilization)})"),
    ("DEFERRED_FUNDS_NEAR_DEADLINE", _ESCALATE,
     lambda ev, cfg: len(_near_deadline_rows(ev, cfg)) > 0,
     lambda ev, cfg: "obligation(s) funded by deferred/delayed funds with <= "
                     f"{cfg.escalation_deadline_pressure_minutes} min settlement slack: "
                     + ", ".join(f"{r['obligation_id']} ({r['slack_minutes']} min)"
                                 for r in _near_deadline_rows(ev, cfg))),
    ("MATERIAL_OR_REPEATED_THRESHOLD_BREACH", _ESCALATE,
     lambda ev, cfg: ev.threshold_penalties > cfg.threshold_penalty_escalation
     or (ev.max_breach_shortfall > cfg.escalation_breach_shortfall
         and ev.max_breach_ticks > cfg.escalation_breach_ticks),
     lambda ev, cfg: f"threshold breach is material/sustained: penalties {ev.threshold_penalties:,.2f} "
                     f"(escalation {cfg.threshold_penalty_escalation:,.2f}); worst account shortfall "
                     f"{ev.max_breach_shortfall:,.2f} over {ev.max_breach_ticks} tick(s)"),

    # ---------------- WARNING ---------------- #
    ("LIQUIDITY_BELOW_WARNING_BUFFER", _WARNING,
     lambda ev, cfg: cfg.escalation_liquidity_buffer <= ev.minimum_cash_buffer < cfg.warning_liquidity_buffer,
     lambda ev, cfg: f"minimum intraday cash buffer {ev.minimum_cash_buffer:,.2f} is below the warning "
                     f"buffer {cfg.warning_liquidity_buffer:,.2f} (still above the escalation buffer)"),
    ("COUNTERPARTY_UTILIZATION_HIGH", _WARNING,
     lambda ev, cfg: cfg.warning_counterparty_utilization <= ev.counterparty_max_utilization
     < cfg.escalation_counterparty_utilization,
     lambda ev, cfg: f"counterparty exposure at {_pct(ev.counterparty_max_utilization)} of a configured limit "
                     f"(warning at {_pct(cfg.warning_counterparty_utilization)})"),
    ("BORROW_UTILIZATION_HIGH", _WARNING,
     lambda ev, cfg: cfg.warning_borrow_utilization <= ev.borrow_max_utilization
     <= cfg.escalation_borrow_utilization,
     lambda ev, cfg: f"borrowing-facility utilization at {_pct(ev.borrow_max_utilization)} of its binding cap "
                     f"(warning at {_pct(cfg.warning_borrow_utilization)}, within limits)"),
    ("THRESHOLD_PENALTY_ABOVE_BASELINE", _WARNING,
     lambda ev, cfg: ev.threshold_penalties >= cfg.threshold_penalty_warning
     or ev.threshold_penalties > cfg.threshold_penalty_baseline * cfg.threshold_penalty_warning_multiple,
     lambda ev, cfg: f"threshold penalties {ev.threshold_penalties:,.2f} are above baseline "
                     f"({cfg.threshold_penalty_baseline:,.2f}) / warning ({cfg.threshold_penalty_warning:,.2f})"),
    ("NON_CRITICAL_REJECTED_ACTIONS", _WARNING,
     lambda ev, cfg: 0 < ev.non_critical_rejected_actions <= cfg.max_allowed_rejected_actions,
     lambda ev, cfg: f"{ev.non_critical_rejected_actions} ordinary rejected/no-op action(s) (within tolerance)"),
    ("PROCESSING_DELAY_PENALTY_IMPACT", _WARNING,
     lambda ev, cfg: ev.deferred_credit_count > 0 and ev.feasible
     and ev.threshold_penalties > cfg.threshold_penalty_baseline,
     lambda ev, cfg: f"processing delays ({ev.deferred_credit_count} deferred credit(s)) coincide with "
                     f"threshold penalties {ev.threshold_penalties:,.2f} above baseline "
                     f"{cfg.threshold_penalty_baseline:,.2f} -- strategy still feasible"),
    ("DEFERRED_FUNDS_APPROACHING_DEADLINE", _WARNING,
     lambda ev, cfg: len(_approaching_deadline_rows(ev, cfg)) > 0,
     lambda ev, cfg: "obligation(s) funded by deferred/delayed funds with "
                     f"{cfg.escalation_deadline_pressure_minutes + 1}-{cfg.warning_deadline_pressure_minutes} min "
                     "settlement slack: "
                     + ", ".join(f"{r['obligation_id']} ({r['slack_minutes']} min)"
                                 for r in _approaching_deadline_rows(ev, cfg))),
)


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #


def evaluate_escalation(
    metrics: SimulationMetrics,
    validation_report: ValidationReport,
    gate_config: Optional[RiskGateConfig] = None,
) -> EscalationDecision:
    """Deterministically classify the validated winning strategy. See module docstring.

    `metrics` is the GA winner's SimulationMetrics (ga_result.best_fitness_result.metrics);
    `validation_report` is the Validation & Risk Agent's independently reproduced verdict.
    The FIRST critical rule is VALIDATION_MISMATCH, so if the GA-reported metrics ever
    diverged from the independent recheck the gate escalates regardless of their values.
    """

    cfg = gate_config or RiskGateConfig()
    ev = _build_evidence(metrics, validation_report, cfg)

    fired = [(rid, sev, msg(ev, cfg)) for (rid, sev, pred, msg) in _RULES if pred(ev, cfg)]

    warning_ids = [rid for (rid, sev, _m) in fired if sev == _WARNING]
    escalate_msgs = [m for (_r, sev, m) in fired if sev == _ESCALATE]
    critical_msgs = [m for (_r, sev, m) in fired if sev == _CRITICAL]
    warning_msgs = [m for (_r, sev, m) in fired if sev == _WARNING]

    promoting_warning_ids = [rid for rid in warning_ids if rid not in _NON_PROMOTING_WARNINGS]
    promoted = len(promoting_warning_ids) >= cfg.max_simultaneous_warnings

    severities = [sev for (_r, sev, _m) in fired]
    if promoted:
        severities.append(_ESCALATE)
    status = EscalationStatus.worst_of(severities)

    triggered = sorted(rid for (rid, _s, _m) in fired)
    if promoted:
        triggered = sorted(triggered + ["MULTIPLE_SOFT_RISKS"])

    reasons = list(critical_msgs) + list(escalate_msgs)
    if promoted:
        reasons.append(
            f"MULTIPLE_SOFT_RISKS: {len(promoting_warning_ids)} independent WARNING rules fired "
            f"simultaneously ({sorted(promoting_warning_ids)}) "
            f">= {cfg.max_simultaneous_warnings} -> promoted to ESCALATE"
        )

    n_critical = len(critical_msgs)
    n_escalate = len(escalate_msgs) + (1 if promoted else 0)
    n_warning = len(warning_msgs)
    risk_score = 100 * n_critical + 10 * n_escalate + 1 * n_warning

    evidence = {
        "economic_outcome": round(ev.economic_outcome, 2),
        "economic_outcome_includes_penalties": cfg.include_penalties_in_economic_outcome,
        "minimum_cash_buffer": round(ev.minimum_cash_buffer, 2),
        "liquidity_shortfall": round(ev.liquidity_shortfall, 2),
        "threshold_penalties": round(ev.threshold_penalties, 2),
        "threshold_penalty_baseline": cfg.threshold_penalty_baseline,
        "worst_account_breach_shortfall": round(ev.max_breach_shortfall, 2),
        "worst_account_breach_ticks": ev.max_breach_ticks,
        "rejected_actions": ev.number_of_rejected_actions,
        "critical_rejected_actions": ev.critical_rejected_actions,
        "non_critical_rejected_actions": ev.non_critical_rejected_actions,
        "realism_notional_rejections": list(ev.realism_notional_rejections),
        "deferred_credit_count": ev.deferred_credit_count,
        "counterparty_max_utilization": round(ev.counterparty_max_utilization, 4),
        "counterparty_rows": [dict(r) for r in ev.counterparty_rows],
        "borrow_max_utilization": round(ev.borrow_max_utilization, 4),
        "borrow_rows": [dict(r) for r in ev.borrow_rows],
        "deadline_pressure_rows": [dict(r) for r in ev.deadline_rows],
        "min_settlement_slack_minutes": ev.min_settlement_slack,
        "obligations_settled": list(ev.obligations_settled),
        "obligations_unfunded": list(ev.obligations_unfunded),
        "hard_constraint_violations": ev.hard_constraint_violations,
        "feasible": ev.feasible,
        "independent_recheck_matches_ga": ev.independent_recheck_matches_ga,
        "warning_rule_count": n_warning,
    }

    return EscalationDecision(
        status=status,
        requires_human_review=status.rank >= _ESCALATE.rank,
        reasons=tuple(reasons),
        warnings=tuple(warning_msgs),
        triggered_rules=tuple(triggered),
        evidence=evidence,
        risk_score=risk_score,
        policy_version=POLICY_VERSION,
    )
