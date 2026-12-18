"""Aggregation / output for the Tier-2 (80-generation) convergence validation
(scripts/run_seed_sweep_tier2.py). Pure formatting + IO over already-computed GA/
simulation results, mirroring src/analytics/sweep_report.py -- no optimization or
simulation logic lives here. Written entirely separately from sweep_report.py /
seed_sweep.* so the Tier-1 outputs are never touched.
"""

import csv
import json
import os
from dataclasses import asdict, dataclass, field
from typing import Optional

from src.analytics.breach_analysis import ThresholdBreachSummary
from src.analytics.liquidity_diagnostics import classify_cumulative_drain_mechanism
from src.data.schemas import CashManagementPlan, MarketScenario
from src.optimization.ga_engine import GAResult

# A run counts as "plateaued" if its best fitness has not changed in the last N
# generations. 15 of 80 (~19%) mirrors the ~25%-of-total-generations tail window used
# for the Tier-1 gen30/gen40 plateau check (10 of 40), scaled to the longer run.
PLATEAU_WINDOW = 15


@dataclass
class Tier2RunRow:
    seed: int
    is_affected_seed: bool  # True for {7, 55, 89, 144}; False for the clean controls {3, 13, 21}
    generations: int
    best_fitness: float
    feasible: bool
    hard_constraint_violations: int
    threshold_penalties: float
    wall_clock_seconds: float
    final_balance_by_account: dict
    threshold_breaches: list = field(default_factory=list)  # list of breach dicts incl. mechanism_check
    best_fitness_gen40: Optional[float] = None  # THIS run's own history at the gen-40 checkpoint
    best_fitness_gen80: Optional[float] = None  # THIS run's final value
    last_improvement_generation: Optional[int] = None
    generations_since_last_improvement: Optional[int] = None
    plateaued: Optional[bool] = None
    tier1_best_fitness: Optional[float] = None
    tier1_threshold_penalties: Optional[float] = None
    tier1_inr_shortfall: Optional[float] = None
    tier2_inr_shortfall: Optional[float] = None
    inr_breach_change: Optional[str] = None
    gen40_matches_tier1_exactly: Optional[bool] = None  # internal-consistency check, see script


def _last_improvement_generation(history: list) -> int:
    """Last generation at which best_fitness strictly improved over the immediately
    preceding generation. Under elitism best_fitness is monotonically non-decreasing, so
    this coincides with the first generation reaching the run's final best_fitness."""

    last_gen = history[0].generation
    for i in range(1, len(history)):
        if history[i].best_fitness != history[i - 1].best_fitness:
            last_gen = history[i].generation
    return last_gen


def _history_value_at(history: list, generation: int) -> Optional[float]:
    for stat in history:
        if stat.generation == generation:
            return stat.best_fitness
    return None


def _classify_inr_change(tier1_shortfall: Optional[float], tier2_shortfall: Optional[float]) -> str:
    if tier1_shortfall is None and tier2_shortfall is None:
        return "none_in_either"
    if tier1_shortfall is not None and tier2_shortfall is None:
        return "disappeared"
    if tier1_shortfall is None and tier2_shortfall is not None:
        return "appeared"
    if tier2_shortfall < tier1_shortfall * 0.95:
        return "decreased"
    if tier2_shortfall > tier1_shortfall * 1.05:
        return "increased"
    return "unchanged"


def _breach_to_dict(breach: ThresholdBreachSummary, plan: CashManagementPlan, scenario: MarketScenario) -> dict:
    d = asdict(breach)
    d["currency"] = breach.currency.value if hasattr(breach.currency, "value") else breach.currency
    mechanism = classify_cumulative_drain_mechanism(breach, plan, scenario)
    d["mechanism_check"] = asdict(mechanism)
    return d


def build_tier2_row(
    seed: int,
    is_affected_seed: bool,
    ga_result: GAResult,
    plan: CashManagementPlan,
    scenario: MarketScenario,
    breaches: list,
    final_balances: dict,
    wall_clock_seconds: float,
    tier1_row: Optional[dict],
) -> Tier2RunRow:
    metrics = ga_result.best_fitness_result.metrics
    history = ga_result.history

    gen40 = _history_value_at(history, 40)
    gen80 = _history_value_at(history, history[-1].generation)
    last_improvement_gen = _last_improvement_generation(history)
    final_gen = history[-1].generation
    since_improvement = final_gen - last_improvement_gen

    tier1_best_fitness = tier1_row["best_fitness"] if tier1_row else None
    tier1_threshold_penalties = tier1_row["threshold_penalties"] if tier1_row else None
    tier1_inr = None
    if tier1_row:
        for b in tier1_row.get("threshold_breaches") or []:
            if b["account_id"] == "acc_d_inr":
                tier1_inr = b["total_shortfall"]
                break
    tier2_inr = next((b.total_shortfall for b in breaches if b.account_id == "acc_d_inr"), None)

    return Tier2RunRow(
        seed=seed,
        is_affected_seed=is_affected_seed,
        generations=final_gen,
        best_fitness=ga_result.best_fitness_result.fitness,
        feasible=ga_result.best_fitness_result.feasible,
        hard_constraint_violations=metrics.hard_constraint_violations,
        threshold_penalties=metrics.threshold_penalties,
        wall_clock_seconds=wall_clock_seconds,
        final_balance_by_account=dict(final_balances),
        threshold_breaches=[_breach_to_dict(b, plan, scenario) for b in breaches],
        best_fitness_gen40=gen40,
        best_fitness_gen80=gen80,
        last_improvement_generation=last_improvement_gen,
        generations_since_last_improvement=since_improvement,
        plateaued=since_improvement >= PLATEAU_WINDOW,
        tier1_best_fitness=tier1_best_fitness,
        tier1_threshold_penalties=tier1_threshold_penalties,
        tier1_inr_shortfall=tier1_inr,
        tier2_inr_shortfall=tier2_inr,
        inr_breach_change=_classify_inr_change(tier1_inr, tier2_inr),
        gen40_matches_tier1_exactly=(gen40 == tier1_best_fitness) if tier1_best_fitness is not None else None,
    )


def save_tier2_outputs(output_dir: str, rows: list) -> None:
    os.makedirs(output_dir, exist_ok=True)

    with open(os.path.join(output_dir, "tier2_80gen.json"), "w") as f:
        json.dump([asdict(r) for r in rows], f, indent=2, default=str)

    csv_fields = [
        "seed", "is_affected_seed", "generations", "best_fitness", "feasible",
        "hard_constraint_violations", "threshold_penalties", "wall_clock_seconds",
        "best_fitness_gen40", "best_fitness_gen80", "last_improvement_generation",
        "generations_since_last_improvement", "plateaued", "tier1_best_fitness",
        "tier1_threshold_penalties", "tier1_inr_shortfall", "tier2_inr_shortfall",
        "inr_breach_change", "gen40_matches_tier1_exactly", "final_balance_by_account",
        "threshold_breach_accounts", "mechanism_detected_any",
    ]
    with open(os.path.join(output_dir, "tier2_80gen.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(csv_fields)
        for r in rows:
            balances_str = "; ".join(f"{a}={b:,.2f}" for a, b in sorted(r.final_balance_by_account.items()))
            breach_str = "; ".join(
                f"{b['account_id']}:{b['currency']}:shortfall={b['total_shortfall']:,.2f}:"
                f"ticks={b['breach_tick_count']}:[{b['first_breach_time']}-{b['last_breach_time']}]"
                for b in r.threshold_breaches
            )
            mechanism_any = any(b["mechanism_check"]["mechanism_detected"] for b in r.threshold_breaches)
            writer.writerow([
                r.seed, r.is_affected_seed, r.generations, r.best_fitness, r.feasible,
                r.hard_constraint_violations, r.threshold_penalties, r.wall_clock_seconds,
                r.best_fitness_gen40, r.best_fitness_gen80, r.last_improvement_generation,
                r.generations_since_last_improvement, r.plateaued, r.tier1_best_fitness,
                r.tier1_threshold_penalties, r.tier1_inr_shortfall, r.tier2_inr_shortfall,
                r.inr_breach_change, r.gen40_matches_tier1_exactly, balances_str, breach_str, mechanism_any,
            ])


def format_tier2_summary(rows: list) -> str:
    lines = ["# Tier 2 (80-Generation) Convergence Validation -- Summary", ""]
    lines.append(f"{'Seed':>6}{'Affected':>10}{'Gen40Fit':>16}{'Gen80Fit':>16}{'LastImp':>9}{'Plateau':>9}"
                 f"{'INRchange':>14}")
    lines.append("-" * 80)
    for r in rows:
        lines.append(
            f"{r.seed:>6}{str(r.is_affected_seed):>10}{(r.best_fitness_gen40 or 0):>16,.0f}"
            f"{r.best_fitness_gen80:>16,.0f}{r.last_improvement_generation:>9}{str(r.plateaued):>9}"
            f"{r.inr_breach_change:>14}"
        )

    lines.append("")
    lines.append("## Internal consistency: gen-40 checkpoint vs Tier-1's recorded result")
    lines.append("")
    for r in rows:
        match = "MATCH" if r.gen40_matches_tier1_exactly else "MISMATCH/N-A"
        lines.append(f"- seed {r.seed}: gen40={r.best_fitness_gen40}, tier1_best_fitness={r.tier1_best_fitness} -> {match}")

    lines.append("")
    lines.append("## Breach / mechanism detail by seed")
    lines.append("")
    for r in rows:
        lines.append(f"### seed {r.seed} ({'affected' if r.is_affected_seed else 'clean control'})")
        if not r.threshold_breaches:
            lines.append("- no threshold breaches")
        for b in r.threshold_breaches:
            mc = b["mechanism_check"]
            lines.append(
                f"- {b['account_id']} ({b['currency']}): shortfall={b['total_shortfall']:,.2f}, "
                f"ticks={b['breach_tick_count']}, window=[{b['first_breach_time']}-{b['last_breach_time']}], "
                f"mechanism_detected={mc['mechanism_detected']} (drain_actions={mc['drain_action_count']}, "
                f"later_obligation={mc['has_later_obligation_on_account']}), "
                f"lend_gaps={mc['lend_gap_checks']}"
            )
        lines.append("")

    return "\n".join(lines)
