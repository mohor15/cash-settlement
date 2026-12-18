"""Validation & Risk Agent (Phase 1): deterministic, independent verification of the
GA's best chromosome.

"Independent" is not rhetorical here: this module does NOT trust
`GAResult.best_fitness_result` at face value. It re-decodes the same
`best_chromosome` and re-runs it through the exact same, unmodified
decode -> simulate -> compute_metrics -> compute_fitness pipeline the GA itself uses,
then compares its own freshly-computed numbers against what the GA reported
(`independent_recheck_matches_ga`). Any divergence (a stale object, a decode bug, a
metrics bug) is surfaced explicitly in `mismatch_details` rather than silently trusted.

No LLM is involved anywhere in this module -- every field on the returned
ValidationReport is produced by plain Python control flow over already-existing,
already-tested functions:
  - src/optimization/chromosome.py::decode
  - src/simulation/simulator.py::run_simulation
  - src/simulation/metrics.py::compute_metrics
  - src/optimization/fitness.py::compute_fitness
  - src/analytics/breach_analysis.py::compute_threshold_breaches
  - src/analytics/liquidity_diagnostics.py::classify_cumulative_drain_mechanism
  - src/analytics/narrative.py::classify_actions
  - src/analytics/strategy_timeline.py::build_strategy_timeline (additive, presentational)
No new threshold/breach/mechanism/no-op logic is reimplemented here -- this module only
orchestrates and summarizes calls to the above.
"""

from dataclasses import asdict

from src.agents.contracts import ValidationReport
from src.analytics.breach_analysis import compute_threshold_breaches
from src.analytics.liquidity_diagnostics import classify_cumulative_drain_mechanism
from src.analytics.narrative import classify_actions
from src.analytics.realism_diagnostics import (
    borrowing_utilization_report,
    counterparty_exposure_report,
    deadline_pressure_report,
    deferred_credit_summary,
    notional_rejections,
    rail_cutoff_misses,
)
from src.analytics.strategy_timeline import build_strategy_timeline
from src.data.enums import ObligationStatus
from src.data.schemas import GAConfig, MarketScenario
from src.optimization.chromosome import decode
from src.optimization.fitness import compute_fitness
from src.optimization.ga_engine import GAResult
from src.simulation.metrics import compute_metrics
from src.simulation.simulator import run_simulation

_FLOAT_TOLERANCE = 1e-6


def _breach_to_dict(breach) -> dict:
    d = asdict(breach)
    d["currency"] = breach.currency.value
    return d


def _no_op_label(record) -> str:
    a = record.action
    return f"{a.action_type.value} {a.amount:.2f} {a.currency.value} at t={a.time}"


def validate(scenario: MarketScenario, config: GAConfig, ga_result: GAResult) -> ValidationReport:
    """Independently decodes and simulates ga_result.best_chromosome, then builds a
    ValidationReport strictly from that fresh recomputation -- never from
    ga_result.best_fitness_result directly (that value is only used for the
    cross-check below, not copied into the report's own fields)."""

    chromosome = ga_result.best_chromosome
    plan = decode(chromosome, scenario, config)
    sim_result = run_simulation(scenario, plan)
    metrics = compute_metrics(scenario, sim_result)
    fitness, feasible = compute_fitness(metrics, config)

    obligation_status = sim_result.final_state.obligation_status
    obligations_met = tuple(sorted(
        ob_id for ob_id, status in obligation_status.items() if status == ObligationStatus.SETTLED
    ))
    obligations_unfunded = tuple(sorted(
        ob_id for ob_id, status in obligation_status.items() if status == ObligationStatus.UNFUNDED_AT_CUTOFF
    ))

    breaches = compute_threshold_breaches(sim_result)
    threshold_breaches = tuple(_breach_to_dict(b) for b in breaches)

    mechanism_checks = [classify_cumulative_drain_mechanism(b, plan, scenario) for b in breaches]
    cumulative_mechanism_flagged = tuple(
        asdict(m) for m in mechanism_checks if m.mechanism_detected
    )

    action_records = classify_actions(plan, sim_result)
    no_op_actions = tuple(_no_op_label(r) for r in action_records if not r.executed)

    # Additive, presentational -- summarizes the plan + sim_result already computed above;
    # runs no simulation and feeds no verdict/gate below.
    strategy_timeline = build_strategy_timeline(scenario, plan, sim_result)

    # Realism-constraint findings, all derived from THIS re-simulation's event log only
    # (src/analytics/realism_diagnostics.py). Every one is () for the default demo
    # scenario (realism flags off). rail_cutoff_violations is the one non-presentational
    # entry -- but it only NAMES obligations already counted in obligations_unfunded /
    # hard_constraint_violations above, so it changes no verdict.
    rail_violations = rail_cutoff_misses(scenario, sim_result)
    exposure_flagged = counterparty_exposure_report(scenario, sim_result)
    deferred_credits = deferred_credit_summary(sim_result)
    realism_rejections = notional_rejections(sim_result)
    # Deterministic diagnostics consumed by the downstream Escalation Gate (never by any
    # verdict here): peak borrowing-facility utilization and per-obligation settlement
    # slack vs. effective release deadline, both from this same re-simulation's event log.
    borrow_utilization = borrowing_utilization_report(scenario, sim_result)
    deadline_pressure = deadline_pressure_report(scenario, sim_result)

    mismatch_details = []
    ga_fitness_result = ga_result.best_fitness_result
    if feasible != ga_fitness_result.feasible:
        mismatch_details.append(
            f"feasible: GA reported {ga_fitness_result.feasible}, independent recheck found {feasible}"
        )
    if metrics.hard_constraint_violations != ga_fitness_result.metrics.hard_constraint_violations:
        mismatch_details.append(
            f"hard_constraint_violations: GA reported {ga_fitness_result.metrics.hard_constraint_violations}, "
            f"independent recheck found {metrics.hard_constraint_violations}"
        )
    if metrics.settlement_obligations_met != ga_fitness_result.metrics.settlement_obligations_met:
        mismatch_details.append(
            f"settlement_obligations_met: GA reported {ga_fitness_result.metrics.settlement_obligations_met}, "
            f"independent recheck found {metrics.settlement_obligations_met}"
        )
    if abs(fitness - ga_fitness_result.fitness) > _FLOAT_TOLERANCE:
        mismatch_details.append(
            f"fitness: GA reported {ga_fitness_result.fitness:.6f}, independent recheck found {fitness:.6f}"
        )
    if abs(metrics.threshold_penalties - ga_fitness_result.metrics.threshold_penalties) > _FLOAT_TOLERANCE:
        mismatch_details.append(
            f"threshold_penalties: GA reported {ga_fitness_result.metrics.threshold_penalties:.6f}, "
            f"independent recheck found {metrics.threshold_penalties:.6f}"
        )

    return ValidationReport(
        feasible=feasible,
        hard_constraint_violations=metrics.hard_constraint_violations,
        obligations_met=obligations_met,
        obligations_unfunded=obligations_unfunded,
        threshold_breaches=threshold_breaches,
        cumulative_mechanism_flagged=cumulative_mechanism_flagged,
        no_op_actions=no_op_actions,
        independent_recheck_matches_ga=len(mismatch_details) == 0,
        mismatch_details=tuple(mismatch_details),
        strategy_timeline=strategy_timeline,
        rail_cutoff_violations=rail_violations,
        counterparty_exposure_flagged=exposure_flagged,
        deferred_credits=deferred_credits,
        realism_notional_rejections=realism_rejections,
        borrowing_utilization=borrow_utilization,
        deadline_pressure=deadline_pressure,
    )
