"""Before/after (pre-C1+C2 vs post-C1+C2) multi-seed validation matrix
(see scripts/run_before_after_matrix.py). Pure analytics/reporting -- no optimizer,
simulator, fitness, mutation, crossover, or repair logic is defined here.
"""

import csv
import json
import os
from dataclasses import asdict, dataclass
from statistics import mean, pstdev
from typing import Optional

from src.data.schemas import CashManagementPlan, Chromosome, GAConfig, MarketScenario
from src.optimization.chromosome import _decode_gene


def count_subdollar_enabled_genes(chromosome: Chromosome, scenario: MarketScenario, config: GAConfig) -> int:
    """Count of enabled genes that decode to a real CashAction (i.e. structurally valid
    and enabled -- _decode_gene returns None otherwise) whose amount is below $1. This is
    a STRICTER, dollar-denominated check than C2's amount_fraction < 1e-6 cutoff -- a
    tiny fraction of a large facility can still decode to several hundred dollars, so
    this is not trivially guaranteed to be zero even after C2; it is measured directly,
    not assumed."""

    count = 0
    for gene in chromosome.action_genes:
        action = _decode_gene(gene, scenario, config)
        if action is not None and action.amount < 1.0:
            count += 1
    return count


@dataclass
class ValidationRow:
    tag: str  # "A" (pre-C1+C2) or "B" (post-C1+C2)
    seed: int
    generations: int
    best_fitness: float
    feasible: bool
    hard_constraint_violations: int
    settlement_obligations_met: int
    total_obligations: int
    threshold_penalties: float
    total_lending_income: float
    fx_cost: float
    transfer_cost: float
    corrected_no_op_count: int  # ACTION_REJECTED + CUTOFF_REACHED
    subdollar_enabled_gene_count: int
    wall_clock_seconds: float


def build_row(
    tag: str, seed: int, generations: int, fitness_result, scenario: MarketScenario,
    chromosome: Chromosome, config: GAConfig, wall_clock_seconds: float,
) -> ValidationRow:
    m = fitness_result.metrics
    return ValidationRow(
        tag=tag,
        seed=seed,
        generations=generations,
        best_fitness=fitness_result.fitness,
        feasible=fitness_result.feasible,
        hard_constraint_violations=m.hard_constraint_violations,
        settlement_obligations_met=m.settlement_obligations_met,
        total_obligations=len(scenario.obligations),
        threshold_penalties=m.threshold_penalties,
        total_lending_income=m.total_lending_income,
        fx_cost=m.fx_cost,
        transfer_cost=m.transfer_cost,
        corrected_no_op_count=m.number_of_rejected_actions + m.cutoff_violations,
        subdollar_enabled_gene_count=count_subdollar_enabled_genes(chromosome, scenario, config),
        wall_clock_seconds=wall_clock_seconds,
    )


def save_rows(output_dir: str, rows: list) -> None:
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "before_after_matrix.json"), "w") as f:
        json.dump([asdict(r) for r in rows], f, indent=2, default=str)

    fields = list(asdict(rows[0]).keys()) if rows else []
    with open(os.path.join(output_dir, "before_after_matrix.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        for r in rows:
            d = asdict(r)
            writer.writerow([d[k] for k in fields])


def _agg(rows: list, key: str) -> dict:
    values = [getattr(r, key) for r in rows]
    return {"mean": mean(values), "std": pstdev(values) if len(values) > 1 else 0.0, "best": max(values)}


def format_summary(rows: list) -> str:
    lines = ["# Before/After (pre-C1+C2 vs post-C1+C2) Multi-Seed Validation", ""]

    lines.append("## Raw per-run results")
    lines.append("")
    header = (f"{'Tag':>4}{'Seed':>6}{'Gens':>6}{'Fitness':>16}{'Feas':>6}{'HardV':>7}"
               f"{'ObligMet':>10}{'ThreshPen':>14}{'LendInc':>12}{'FXcost':>10}{'XferCost':>10}"
               f"{'NoOp':>6}{'SubDollar':>10}")
    lines.append(header)
    lines.append("-" * len(header))
    for r in sorted(rows, key=lambda r: (r.generations, r.tag, r.seed)):
        lines.append(
            f"{r.tag:>4}{r.seed:>6}{r.generations:>6}{r.best_fitness:>16,.0f}{str(r.feasible):>6}"
            f"{r.hard_constraint_violations:>7}{r.settlement_obligations_met:>4}/{r.total_obligations:<5}"
            f"{r.threshold_penalties:>14,.1f}{r.total_lending_income:>12,.0f}{r.fx_cost:>10,.0f}"
            f"{r.transfer_cost:>10,.0f}{r.corrected_no_op_count:>6}{r.subdollar_enabled_gene_count:>10}"
        )

    lines.append("")
    lines.append("## Aggregate by (tag, generations)")
    lines.append("")
    for gens in sorted({r.generations for r in rows}):
        for tag in ["A", "B"]:
            group = [r for r in rows if r.generations == gens and r.tag == tag]
            if not group:
                continue
            fit = _agg(group, "best_fitness")
            feasible_rate = sum(1 for r in group if r.feasible) / len(group) * 100
            lines.append(f"### tag={tag} generations={gens} (n={len(group)})")
            lines.append(f"- fitness: mean={fit['mean']:,.2f} std={fit['std']:,.2f} best={fit['best']:,.2f}")
            lines.append(f"- feasibility rate: {feasible_rate:.0f}%")
            lines.append(f"- mean obligations met: {mean(r.settlement_obligations_met for r in group):.2f} / {group[0].total_obligations}")
            lines.append(f"- mean threshold penalty: {mean(r.threshold_penalties for r in group):,.2f}")
            lines.append(f"- mean lending income: {mean(r.total_lending_income for r in group):,.2f}")
            lines.append(f"- mean fx cost: {mean(r.fx_cost for r in group):,.2f}")
            lines.append(f"- mean transfer cost: {mean(r.transfer_cost for r in group):,.2f}")
            lines.append(f"- mean corrected no-op count: {mean(r.corrected_no_op_count for r in group):.2f}")
            lines.append(f"- mean sub-$1 enabled gene count: {mean(r.subdollar_enabled_gene_count for r in group):.2f}")
            lines.append("")

    return "\n".join(lines)
