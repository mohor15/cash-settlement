"""Deterministic reporting: console tables + JSON/CSV/Markdown artifacts under results/.

Pure formatting/IO module -- takes already-computed GA results, simulation results, and
comparison rows and renders them. No optimization or simulation logic lives here.
"""

import csv
import json
import os
from dataclasses import asdict

from src.analytics.comparison import ComparisonRow
from src.data.enums import EventType
from src.data.schemas import CashManagementPlan, MarketScenario, SimulationResult
from src.data.scenario import get_account
from src.optimization.ga_engine import GAResult


def _fmt_time(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _fmt_money(x: float) -> str:
    return f"{x:,.2f}"


def format_comparison_table(rows: list[ComparisonRow]) -> str:
    header = f"{'Metric':<24}{'GA':>18}{'Random':>18}{'Improvement':>16}"
    lines = [header, "-" * len(header)]
    for row in rows:
        improvement = f"{row.improvement_pct:+.1f}%" if row.improvement_pct is not None else "n/a"
        lines.append(f"{row.label:<24}{row.ga_value:>18,.2f}{row.random_value:>18,.2f}{improvement:>16}")
    return "\n".join(lines)


def format_strategy_timeline(plan: CashManagementPlan, scenario: MarketScenario) -> str:
    lines = ["Strategy Timeline:", "-" * 60]
    entries = []
    for action in plan.actions:
        entries.append((action.time, f"{action.action_type.value:<18} {_fmt_money(action.amount):>18} "
                                       f"{action.currency.value} src={action.source_account_id or '-'} "
                                       f"dst={action.dest_account_id or '-'} facility={action.facility_id or '-'}"))
    for decision in plan.obligation_decisions:
        entries.append((decision.execute_time, f"{'SETTLE':<18} obligation={decision.obligation_id}"))
    for t, text in sorted(entries, key=lambda e: e[0]):
        lines.append(f"{_fmt_time(t)}  {text}")
    return "\n".join(lines)


def format_bank_balance_summary(result: SimulationResult, scenario: MarketScenario) -> str:
    lines = ["Bank-Level Balance Summary:", "-" * 60,
              f"{'Account':<14}{'Bank':<10}{'Currency':<10}{'Opening':>16}{'Final':>16}{'Threshold':>16}"]
    for account in scenario.accounts:
        final = result.final_state.balances[account.account_id]
        lines.append(
            f"{account.account_id:<14}{account.bank_id:<10}{account.currency.value:<10}"
            f"{account.opening_balance:>16,.0f}{final:>16,.0f}{account.min_threshold:>16,.0f}"
        )
    return "\n".join(lines)


def format_event_log(result: SimulationResult, limit: int = 60) -> str:
    lines = ["Event Log:", "-" * 60]
    for e in sorted(result.events, key=lambda ev: ev.timestamp)[:limit]:
        currency = e.currency.value if e.currency else ""
        amount = f"{e.amount:,.2f}" if e.amount is not None else ""
        lines.append(f"{_fmt_time(e.timestamp)}  {e.event_type.value:<20}{e.account_id or '':<12}"
                      f"{currency:<6}{amount:>16}  {e.description}")
    if len(result.events) > limit:
        lines.append(f"... ({len(result.events) - limit} more events)")
    return "\n".join(lines)


def format_convergence(ga_result: GAResult) -> str:
    lines = ["GA Convergence Summary:", "-" * 60,
              f"{'Gen':>4}{'Best Fitness':>18}{'Avg Fitness':>18}{'Feasible':>10}"]
    for stat in ga_result.history:
        lines.append(f"{stat.generation:>4}{stat.best_fitness:>18,.0f}{stat.avg_fitness:>18,.0f}{stat.feasible_count:>10}")
    return "\n".join(lines)


def save_results(
    output_dir: str,
    scenario: MarketScenario,
    ga_result: GAResult,
    best_plan: CashManagementPlan,
    best_sim_result: SimulationResult,
    comparison_rows: list[ComparisonRow],
) -> None:
    os.makedirs(output_dir, exist_ok=True)

    summary = {
        "scenario_id": scenario.scenario_id,
        "best_fitness": ga_result.best_fitness_result.fitness,
        "feasible": ga_result.best_fitness_result.feasible,
        "metrics": asdict(ga_result.best_fitness_result.metrics),
        "convergence": [asdict(stat) for stat in ga_result.history],
        "comparison": [asdict(row) for row in comparison_rows],
    }
    with open(os.path.join(output_dir, "experiment_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)

    with open(os.path.join(output_dir, "comparison.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Metric", "GA", "Random", "Improvement %"])
        for row in comparison_rows:
            writer.writerow([row.label, row.ga_value, row.random_value, row.improvement_pct])

    with open(os.path.join(output_dir, "report.md"), "w") as f:
        f.write(f"# Cash Settlement Optimizer AI -- Experiment Report\n\n")
        f.write(f"Scenario: `{scenario.scenario_id}`\n\n")
        f.write("## GA vs Random Baseline\n\n```\n")
        f.write(format_comparison_table(comparison_rows))
        f.write("\n```\n\n## GA Convergence\n\n```\n")
        f.write(format_convergence(ga_result))
        f.write("\n```\n\n## Best Strategy Timeline\n\n```\n")
        f.write(format_strategy_timeline(best_plan, scenario))
        f.write("\n```\n\n## Bank Balance Summary\n\n```\n")
        f.write(format_bank_balance_summary(best_sim_result, scenario))
        f.write("\n```\n")
