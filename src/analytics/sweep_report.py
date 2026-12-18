"""Aggregation / output for the multi-seed convergence-stability sweep
(scripts/run_seed_sweep.py). Pure formatting + IO over already-computed GA/simulation
results -- no optimization or simulation logic lives here, mirroring src/analytics/report.py.
"""

import csv
import json
import os
from dataclasses import asdict, dataclass, field
from typing import Optional

from src.analytics.breach_analysis import ThresholdBreachSummary, draining_actions_for_account
from src.data.schemas import CashManagementPlan
from src.optimization.ga_engine import GAResult


@dataclass
class SweepRunRow:
    seed: int
    generations: int
    is_existing_baseline: bool
    best_fitness: float
    feasible: bool
    hard_constraint_violations: int
    threshold_penalties: float
    total_lending_income: float
    total_borrowing_cost: float
    fx_cost: float
    transfer_cost: float
    idle_cash: float
    cash_utilization: float
    liquidity_ratio: float
    settlement_obligations_met: int
    number_of_rejected_actions: int
    wall_clock_seconds: Optional[float]
    final_balance_by_account: Optional[dict] = None
    threshold_breaches: list = field(default_factory=list)  # list of dicts, see _breach_to_dict
    best_fitness_gen30: Optional[float] = None
    best_fitness_gen40: Optional[float] = None
    improvement_gen30_to_40: Optional[float] = None
    generations_since_last_improvement: Optional[int] = None
    notes: Optional[str] = None


def _convergence_diagnostics(history: list[dict]) -> dict:
    """history: list of {"generation": int, "best_fitness": float, ...} dicts (works for
    both a freshly-computed GAResult.history, asdict'd, and the pre-existing baseline's
    JSON-loaded convergence list -- same shape either way)."""

    by_gen = {h["generation"]: h["best_fitness"] for h in history}
    gen30 = by_gen.get(30)
    gen40 = by_gen.get(40)
    improvement = (gen40 - gen30) if (gen30 is not None and gen40 is not None) else None

    since_improvement = None
    if history:
        final_gen = history[-1]["generation"]
        final_best = history[-1]["best_fitness"]
        for h in history:
            if h["best_fitness"] == final_best:
                since_improvement = final_gen - h["generation"]
                break

    return {
        "best_fitness_gen30": gen30,
        "best_fitness_gen40": gen40,
        "improvement_gen30_to_40": improvement,
        "generations_since_last_improvement": since_improvement,
    }


def _breach_to_dict(breach: ThresholdBreachSummary, plan: Optional[CashManagementPlan]) -> dict:
    d = asdict(breach)
    d["currency"] = breach.currency.value if hasattr(breach.currency, "value") else breach.currency
    d["draining_actions"] = (
        [
            {
                "action_type": a.action_type.value,
                "time": a.time,
                "amount": a.amount,
                "dest_account_id": a.dest_account_id,
                "facility_id": a.facility_id,
            }
            for a in draining_actions_for_account(plan, breach.account_id)
        ]
        if plan is not None
        else None
    )
    return d


def build_sweep_row(
    seed: int,
    generations: int,
    ga_result: GAResult,
    plan: CashManagementPlan,
    breaches: list[ThresholdBreachSummary],
    final_balances: dict,
    wall_clock_seconds: float,
) -> SweepRunRow:
    metrics = ga_result.best_fitness_result.metrics
    diag = _convergence_diagnostics([asdict(stat) for stat in ga_result.history])
    return SweepRunRow(
        seed=seed,
        generations=generations,
        is_existing_baseline=False,
        best_fitness=ga_result.best_fitness_result.fitness,
        feasible=ga_result.best_fitness_result.feasible,
        hard_constraint_violations=metrics.hard_constraint_violations,
        threshold_penalties=metrics.threshold_penalties,
        total_lending_income=metrics.total_lending_income,
        total_borrowing_cost=metrics.total_borrowing_cost,
        fx_cost=metrics.fx_cost,
        transfer_cost=metrics.transfer_cost,
        idle_cash=metrics.idle_cash,
        cash_utilization=metrics.cash_utilization,
        liquidity_ratio=metrics.liquidity_ratio,
        settlement_obligations_met=metrics.settlement_obligations_met,
        number_of_rejected_actions=metrics.number_of_rejected_actions,
        wall_clock_seconds=wall_clock_seconds,
        final_balance_by_account=dict(final_balances),
        threshold_breaches=[_breach_to_dict(b, plan) for b in breaches],
        **diag,
    )


def build_existing_baseline_row(seed: int, generations: int, existing_summary: dict) -> SweepRunRow:
    """Builds the seed-42 row strictly from the already-persisted results/experiment_summary.json
    -- this seed is never rerun. Per-account final balances, threshold-breach detail, and
    wall-clock time were not saved in structured form by the original run, so those fields
    are left as None/empty with an explanatory note rather than reconstructed or re-simulated."""

    metrics = existing_summary["metrics"]
    diag = _convergence_diagnostics(existing_summary["convergence"])
    return SweepRunRow(
        seed=seed,
        generations=generations,
        is_existing_baseline=True,
        best_fitness=existing_summary["best_fitness"],
        feasible=existing_summary["feasible"],
        hard_constraint_violations=metrics["hard_constraint_violations"],
        threshold_penalties=metrics["threshold_penalties"],
        total_lending_income=metrics["total_lending_income"],
        total_borrowing_cost=metrics["total_borrowing_cost"],
        fx_cost=metrics["fx_cost"],
        transfer_cost=metrics["transfer_cost"],
        idle_cash=metrics["idle_cash"],
        cash_utilization=metrics["cash_utilization"],
        liquidity_ratio=metrics["liquidity_ratio"],
        settlement_obligations_met=metrics["settlement_obligations_met"],
        number_of_rejected_actions=metrics["number_of_rejected_actions"],
        wall_clock_seconds=None,
        final_balance_by_account=None,
        threshold_breaches=[],
        notes=(
            "Existing baseline (seed 42), not rerun. Per-account final balances, structured "
            "threshold-breach detail, and wall-clock time were not persisted in structured form "
            "by the original run -- see results/report.md (Bank Balance Summary / Event Log) for "
            "the equivalent text-format detail."
        ),
        **diag,
    )


def save_sweep_outputs(output_dir: str, rows: list[SweepRunRow]) -> None:
    os.makedirs(output_dir, exist_ok=True)

    with open(os.path.join(output_dir, "seed_sweep.json"), "w") as f:
        json.dump([asdict(r) for r in rows], f, indent=2, default=str)

    csv_fields = [
        "seed", "generations", "is_existing_baseline", "best_fitness", "feasible",
        "hard_constraint_violations", "threshold_penalties", "total_lending_income",
        "total_borrowing_cost", "fx_cost", "transfer_cost", "idle_cash", "cash_utilization",
        "liquidity_ratio", "settlement_obligations_met", "number_of_rejected_actions",
        "wall_clock_seconds", "best_fitness_gen30", "best_fitness_gen40",
        "improvement_gen30_to_40", "generations_since_last_improvement",
        "final_balance_by_account", "threshold_breach_accounts", "notes",
    ]
    with open(os.path.join(output_dir, "seed_sweep.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(csv_fields)
        for r in rows:
            balances_str = (
                "; ".join(f"{acct}={bal:,.2f}" for acct, bal in sorted(r.final_balance_by_account.items()))
                if r.final_balance_by_account is not None
                else ""
            )
            breach_str = "; ".join(
                f"{b['account_id']}:{b['currency']}:shortfall={b['total_shortfall']:,.2f}:"
                f"ticks={b['breach_tick_count']}:[{b['first_breach_time']}-{b['last_breach_time']}]"
                for b in r.threshold_breaches
            )
            writer.writerow([
                r.seed, r.generations, r.is_existing_baseline, r.best_fitness, r.feasible,
                r.hard_constraint_violations, r.threshold_penalties, r.total_lending_income,
                r.total_borrowing_cost, r.fx_cost, r.transfer_cost, r.idle_cash, r.cash_utilization,
                r.liquidity_ratio, r.settlement_obligations_met, r.number_of_rejected_actions,
                r.wall_clock_seconds, r.best_fitness_gen30, r.best_fitness_gen40,
                r.improvement_gen30_to_40, r.generations_since_last_improvement,
                balances_str, breach_str, r.notes or "",
            ])


def format_sweep_summary(rows: list[SweepRunRow], avg_random_baseline_fitness: Optional[float] = None) -> str:
    lines = ["# Multi-Seed Convergence/Stability Sweep -- Tier 1 Summary", ""]
    if avg_random_baseline_fitness is not None:
        lines.append(f"Random baseline avg fitness (reused across all seeds): {avg_random_baseline_fitness:,.2f}")
        lines.append("")

    lines.append(f"{'Seed':>6}{'Baseline':>10}{'Fitness':>18}{'Feasible':>10}{'HardViol':>10}"
                  f"{'ThreshPen':>14}{'Breaches':>10}{'SinceImp':>10}")
    lines.append("-" * 88)
    for r in rows:
        lines.append(
            f"{r.seed:>6}{('yes' if r.is_existing_baseline else ''):>10}{r.best_fitness:>18,.2f}"
            f"{str(r.feasible):>10}{r.hard_constraint_violations:>10}{r.threshold_penalties:>14,.2f}"
            f"{len(r.threshold_breaches):>10}"
            f"{(r.generations_since_last_improvement if r.generations_since_last_improvement is not None else -1):>10}"
        )

    lines.append("")
    lines.append("## Threshold breaches by seed")
    lines.append("")
    for r in rows:
        if not r.threshold_breaches and not r.is_existing_baseline:
            continue
        label = f"seed {r.seed}" + (" (existing baseline)" if r.is_existing_baseline else "")
        lines.append(f"### {label}")
        if r.is_existing_baseline:
            lines.append(f"- {r.notes}")
        elif not r.threshold_breaches:
            lines.append("- no threshold breaches")
        else:
            for b in r.threshold_breaches:
                lines.append(
                    f"- {b['account_id']} ({b['currency']}): shortfall={b['total_shortfall']:,.2f}, "
                    f"ticks={b['breach_tick_count']}, window=[{b['first_breach_time']}-{b['last_breach_time']}], "
                    f"draining_actions={len(b['draining_actions'] or [])}"
                )
        lines.append("")

    breaching = [r for r in rows if not r.is_existing_baseline and r.threshold_breaches]
    non_baseline = [r for r in rows if not r.is_existing_baseline]
    lines.append("## Convergence / Tier-2 justification check")
    lines.append("")
    lines.append(f"- New (non-baseline) runs: {len(non_baseline)}")
    lines.append(f"- New runs with at least one threshold breach: {len(breaching)}")
    still_improving = [r for r in breaching if (r.generations_since_last_improvement or 0) < 5]
    lines.append(
        f"- Breaching runs still improving within the last 5 generations "
        f"(generations_since_last_improvement < 5): {len(still_improving)} of {len(breaching)}"
    )
    lines.append(
        "- Per the experiment design: Tier 2 (generations=80) is justified only if a "
        "meaningful fraction of breaching seeds are NOT yet plateaued (i.e. "
        "generations_since_last_improvement is small relative to total generations run). "
        "Inspect the per-seed table/JSON above before deciding whether to run it."
    )

    return "\n".join(lines)
