"""Builds the GA-vs-random-baseline comparison table (section 22/31 of the design
brief). Both sides are evaluated through the exact same simulator/metrics/fitness
pipeline under the exact same frozen scenario -- only how the candidate plan was
generated differs."""

from dataclasses import dataclass
from typing import Optional

from src.data.schemas import FitnessResult

# metric_key -> (display label, higher_is_better)
_COMPARISON_METRICS: list[tuple[str, str, bool]] = [
    ("fitness", "Fitness", True),
    ("total_borrowing_cost", "Borrowing Cost", False),
    ("total_lending_income", "Lending Income", True),
    ("net_financing_cost", "Net Financing Cost", False),
    ("threshold_penalties", "Threshold Penalty", False),
    ("transfer_cost", "Transfer Cost", False),
    ("fx_cost", "FX Cost", False),
    ("peak_cash_usage", "Peak Cash Usage", False),
    ("minimum_cash_buffer", "Minimum Cash Buffer", True),
    ("liquidity_ratio", "Liquidity Ratio", True),
    ("idle_cash", "Idle Cash", False),
    ("number_of_borrow_operations", "Borrow Operations", None),
    ("number_of_lending_operations", "Lending Operations", None),
    ("number_of_transfers", "Transfers", None),
    ("number_of_fx_conversions", "FX Conversions", None),
    ("settlement_obligations_met", "Obligations Met", True),
    ("hard_constraint_violations", "Constraint Violations", False),
]


@dataclass
class ComparisonRow:
    label: str
    ga_value: float
    random_value: float
    improvement_pct: Optional[float]  # None when not meaningfully comparable (e.g. baseline == 0)


def _value(result: FitnessResult, key: str) -> float:
    if key == "fitness":
        return result.fitness
    return getattr(result.metrics, key)


def build_comparison(ga_result: FitnessResult, random_result: FitnessResult) -> list[ComparisonRow]:
    rows = []
    for key, label, higher_is_better in _COMPARISON_METRICS:
        ga_value = _value(ga_result, key)
        random_value = _value(random_result, key)

        if higher_is_better is None or abs(random_value) < 1e-9:
            improvement = None
        elif higher_is_better:
            improvement = (ga_value - random_value) / abs(random_value) * 100.0
        else:
            improvement = (random_value - ga_value) / abs(random_value) * 100.0

        rows.append(ComparisonRow(label=label, ga_value=ga_value, random_value=random_value,
                                   improvement_pct=improvement))
    return rows


def pick_best_baseline(baseline_results: list[FitnessResult]) -> FitnessResult:
    return max(baseline_results, key=lambda r: r.fitness)


def average_baseline_fitness(baseline_results: list[FitnessResult]) -> float:
    return sum(r.fitness for r in baseline_results) / len(baseline_results)
