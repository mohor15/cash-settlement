"""Post-fix multi-seed validation of apply_cumulative_liquidity_repair (see
scripts/run_post_fix_validation.py). Pure analytics/reporting -- no optimizer,
simulator, fitness, mutation, crossover, repair, or generation logic is defined or
modified here; this module only calls the existing, unmodified
chromosome.py::apply_cumulative_liquidity_repair and reads already-computed results.
"""

import copy
import csv
import json
import os
from dataclasses import asdict, dataclass, field
from typing import Optional

from src.analytics.breach_analysis import ThresholdBreachSummary, draining_actions_for_account
from src.data.schemas import CashManagementPlan, Chromosome, GAConfig, MarketScenario, SimulationMetrics
from src.optimization.chromosome import _DRAIN_TYPES, apply_cumulative_liquidity_repair

_EPS = 1e-6


def _account_has_later_obligation(scenario: MarketScenario, account_id: str, at_or_before: int,
                                    execute_time_by_obligation: dict) -> bool:
    """Same tick-ordering convention as apply_cumulative_liquidity_repair itself: an
    obligation settling at the SAME time as the last drain counts as 'later' (inclusive),
    since actions precede settlement within a tick (see that function's own docstring)."""
    return any(
        ob.account_id == account_id and execute_time_by_obligation.get(ob.obligation_id, ob.earliest_time) >= at_or_before
        for ob in scenario.obligations
    )


def classify_mechanism(
    breach: ThresholdBreachSummary, plan: CashManagementPlan, scenario: MarketScenario,
    execute_time_by_obligation: dict,
) -> dict:
    """Whether a threshold breach matches the 'two or more discretionary draining
    actions (LEND/FX_CONVERT/TRANSFER/REPAY -- exactly the set apply_cumulative_liquidity_
    repair itself treats as draining, imported from chromosome.py rather than
    redefined) combine on this account ahead of a later obligation' pattern this repair
    targets, vs. a single-cause or non-discretionary-drain breach (e.g. the separate
    USD/BORROW-sizing mechanism)."""

    draining = [a for a in draining_actions_for_account(plan, breach.account_id) if a.action_type in _DRAIN_TYPES]
    last_drain_time = max((a.time for a in draining), default=-1)
    has_later_ob = _account_has_later_obligation(scenario, breach.account_id, last_drain_time, execute_time_by_obligation)
    return {
        "account_id": breach.account_id,
        "drain_action_count": len(draining),
        "mechanism_detected": len(draining) >= 2 and has_later_ob,
    }


def count_binding_cumulative_constraints(chromosome: Chromosome, scenario: MarketScenario, config: GAConfig) -> dict:
    """Proxy for 'how many discretionary draining genes in the final winning chromosome
    are currently sitting at a binding cumulative-liquidity constraint' -- NOT a log of
    every historical trim during the GA run (that would require instrumenting repair()
    itself, out of scope for this read-only validation; see the audit turn's discussion).

    Method: for each enabled draining gene, bump its amount_fraction to 1.0 (its
    ceiling) on a throwaway deep copy and re-run the REAL, unmodified
    apply_cumulative_liquidity_repair on that copy. If the SAME gene gets trimmed back
    down, it means the account's other flows leave no room for this gene to sit any
    higher than it currently does -- i.e. it is at (or very near) the binding
    constraint in the final solution. Calls the actual production function on a
    perturbed copy; does not reimplement or approximate its balance logic."""

    binding_indices = []
    headroom_consumed = 0.0
    for i, gene in enumerate(chromosome.action_genes):
        if not (gene.enabled and gene.action_type in _DRAIN_TYPES):
            continue
        trial = copy.deepcopy(chromosome)
        trial.action_genes[i].amount_fraction = 1.0
        apply_cumulative_liquidity_repair(trial, scenario, config)
        if trial.action_genes[i].amount_fraction < 1.0 - _EPS:
            binding_indices.append(i)
            headroom_consumed += 1.0 - trial.action_genes[i].amount_fraction
    return {"binding_gene_count": len(binding_indices), "binding_gene_indices": binding_indices,
            "headroom_consumed_fraction_units": headroom_consumed}


@dataclass
class PostFixRow:
    seed: int
    pre_fix_best_fitness: Optional[float]
    post_fix_best_fitness: float
    fitness_delta: Optional[float]
    feasible: bool
    hard_constraint_violations: int
    settlement_obligations_met: int
    total_obligations: int
    threshold_penalties: float
    pre_fix_threshold_penalties: Optional[float]
    inr_breach_shortfall: Optional[float]
    pre_fix_inr_breach_shortfall: Optional[float]
    cumulative_mechanism_breach_count: int
    total_breach_count: int
    non_mechanism_breach_accounts: list
    total_lending_income: float
    cash_utilization: float
    number_of_rejected_actions: int
    binding_cumulative_constraints: int
    headroom_consumed_fraction_units: float
    threshold_breaches: list = field(default_factory=list)


def build_post_fix_row(
    seed: int, fitness_result, plan: CashManagementPlan, scenario: MarketScenario,
    execute_time_by_obligation: dict, breaches: list, binding_info: dict, pre_fix_row: Optional[dict],
) -> PostFixRow:
    metrics: SimulationMetrics = fitness_result.metrics

    mechanism_checks = [classify_mechanism(b, plan, scenario, execute_time_by_obligation) for b in breaches]
    mechanism_count = sum(1 for m in mechanism_checks if m["mechanism_detected"])
    non_mechanism_accounts = sorted({m["account_id"] for m in mechanism_checks if not m["mechanism_detected"]})

    inr_breach = next((b for b in breaches if b.account_id == "acc_d_inr"), None)
    pre_inr = None
    pre_fitness = pre_threshold = None
    if pre_fix_row:
        pre_fitness = pre_fix_row.get("best_fitness")
        pre_threshold = pre_fix_row.get("threshold_penalties")
        # Tier-1 seed_sweep.json rows don't carry structured breach detail for every
        # seed the same way (seed 42's baseline row has none); fall back gracefully.
        for b in pre_fix_row.get("threshold_breaches") or []:
            if b.get("account_id") == "acc_d_inr":
                pre_inr = b.get("total_shortfall")
                break

    return PostFixRow(
        seed=seed,
        pre_fix_best_fitness=pre_fitness,
        post_fix_best_fitness=fitness_result.fitness,
        fitness_delta=(fitness_result.fitness - pre_fitness) if pre_fitness is not None else None,
        feasible=fitness_result.feasible,
        hard_constraint_violations=metrics.hard_constraint_violations,
        settlement_obligations_met=metrics.settlement_obligations_met,
        total_obligations=len(scenario.obligations),
        threshold_penalties=metrics.threshold_penalties,
        pre_fix_threshold_penalties=pre_threshold,
        inr_breach_shortfall=inr_breach.total_shortfall if inr_breach else None,
        pre_fix_inr_breach_shortfall=pre_inr,
        cumulative_mechanism_breach_count=mechanism_count,
        total_breach_count=len(breaches),
        non_mechanism_breach_accounts=non_mechanism_accounts,
        total_lending_income=metrics.total_lending_income,
        cash_utilization=metrics.cash_utilization,
        number_of_rejected_actions=metrics.number_of_rejected_actions,
        binding_cumulative_constraints=binding_info["binding_gene_count"],
        headroom_consumed_fraction_units=binding_info["headroom_consumed_fraction_units"],
        threshold_breaches=[{**asdict(b), "currency": b.currency.value} for b in breaches],
    )


def save_post_fix_outputs(output_dir: str, rows: list) -> None:
    os.makedirs(output_dir, exist_ok=True)

    with open(os.path.join(output_dir, "post_fix_validation.json"), "w") as f:
        json.dump([asdict(r) for r in rows], f, indent=2, default=str)

    fields = [
        "seed", "pre_fix_best_fitness", "post_fix_best_fitness", "fitness_delta", "feasible",
        "hard_constraint_violations", "settlement_obligations_met", "total_obligations",
        "threshold_penalties", "pre_fix_threshold_penalties", "inr_breach_shortfall",
        "pre_fix_inr_breach_shortfall", "cumulative_mechanism_breach_count", "total_breach_count",
        "non_mechanism_breach_accounts", "total_lending_income", "cash_utilization",
        "number_of_rejected_actions", "binding_cumulative_constraints", "headroom_consumed_fraction_units",
    ]
    with open(os.path.join(output_dir, "post_fix_validation.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        for r in rows:
            row_dict = asdict(r)
            writer.writerow([
                row_dict["seed"], row_dict["pre_fix_best_fitness"], row_dict["post_fix_best_fitness"],
                row_dict["fitness_delta"], row_dict["feasible"], row_dict["hard_constraint_violations"],
                row_dict["settlement_obligations_met"], row_dict["total_obligations"],
                row_dict["threshold_penalties"], row_dict["pre_fix_threshold_penalties"],
                row_dict["inr_breach_shortfall"], row_dict["pre_fix_inr_breach_shortfall"],
                row_dict["cumulative_mechanism_breach_count"], row_dict["total_breach_count"],
                ";".join(row_dict["non_mechanism_breach_accounts"]), row_dict["total_lending_income"],
                row_dict["cash_utilization"], row_dict["number_of_rejected_actions"],
                row_dict["binding_cumulative_constraints"], row_dict["headroom_consumed_fraction_units"],
            ])


def format_post_fix_summary(rows: list) -> str:
    lines = ["# Post-Fix Cumulative-Liquidity Repair -- Multi-Seed Validation", ""]
    lines.append(f"{'Seed':>6}{'PreFit':>16}{'PostFit':>16}{'Delta':>16}{'Feas':>7}{'HardV':>7}"
                 f"{'ObligMet':>10}{'INR pre':>14}{'INR post':>14}{'MechCnt':>9}{'OtherAcct':>12}")
    lines.append("-" * 130)
    for r in rows:
        lines.append(
            f"{r.seed:>6}{(r.pre_fix_best_fitness or 0):>16,.0f}{r.post_fix_best_fitness:>16,.0f}"
            f"{(r.fitness_delta or 0):>16,.0f}{str(r.feasible):>7}{r.hard_constraint_violations:>7}"
            f"{r.settlement_obligations_met:>4}/{r.total_obligations:<5}"
            f"{(r.pre_fix_inr_breach_shortfall or 0):>14,.0f}{(r.inr_breach_shortfall or 0):>14,.0f}"
            f"{r.cumulative_mechanism_breach_count:>9}{','.join(r.non_mechanism_breach_accounts):>12}"
        )

    lines.append("")
    lines.append("## Mechanism elimination check")
    lines.append("")
    eliminated = sum(1 for r in rows if (r.pre_fix_inr_breach_shortfall or 0) > 0 and r.cumulative_mechanism_breach_count == 0)
    had_pre = sum(1 for r in rows if (r.pre_fix_inr_breach_shortfall or 0) > 0)
    still_present = sum(1 for r in rows if r.cumulative_mechanism_breach_count > 0)
    lines.append(f"- Seeds with a pre-fix INR cumulative-drain breach: {had_pre}")
    lines.append(f"- Of those, fully eliminated post-fix (no cumulative-mechanism breach remains): {eliminated}")
    lines.append(f"- Seeds with ANY cumulative-mechanism breach remaining post-fix (any account): {still_present}")

    lines.append("")
    lines.append("## Side-effect checks")
    lines.append("")
    lines.append(f"- Seeds with hard_constraint_violations > 0: {sum(1 for r in rows if r.hard_constraint_violations > 0)}")
    lines.append(f"- Seeds with obligations NOT fully met: {sum(1 for r in rows if r.settlement_obligations_met < r.total_obligations)}")
    lines.append(f"- Seeds with post-fix fitness WORSE than pre-fix: {sum(1 for r in rows if (r.fitness_delta or 0) < 0)}")
    lines.append(f"- Seeds with any non-mechanism breach account (e.g. USD/BORROW-sizing, unrelated to this fix): "
                 f"{sum(1 for r in rows if r.non_mechanism_breach_accounts)}")

    lines.append("")
    lines.append("## Per-seed threshold breach detail")
    lines.append("")
    for r in rows:
        lines.append(f"### seed {r.seed}")
        if not r.threshold_breaches:
            lines.append("- no threshold breaches")
        for b in r.threshold_breaches:
            lines.append(f"- {b['account_id']} ({b['currency']}): shortfall={b['total_shortfall']:,.2f}, "
                         f"ticks={b['breach_tick_count']}, window=[{b['first_breach_time']}-{b['last_breach_time']}]")
        lines.append("")

    return "\n".join(lines)
