"""Optimization Agent (Phase 1): a thin, non-duplicating adapter over the existing GA.

This module contains NO optimization logic of its own -- no selection, crossover,
mutation, repair, or fitness code. It exists solely so the agent layer has a single,
stable call site for "run the optimizer," while the actual algorithm remains entirely
owned by src/optimization/ga_engine.py::run_ga, unmodified.
"""

from typing import Optional

from src.data.schemas import GAConfig, MarketScenario
from src.optimization.ga_engine import GAResult, run_ga
from src.optimization.pair_withdraw_stats import PairWithdrawStats


def run_optimization(
    scenario: MarketScenario, config: GAConfig, stats: Optional[PairWithdrawStats] = None
) -> GAResult:
    """Delegates directly to the existing, unmodified GA and returns the exact same
    GAResult run_ga() itself produces -- no wrapping, no retries, no alternate
    optimization path. `stats` is passed through unchanged (optional, defaults to None,
    matching run_ga's own signature) purely for parity with the existing instrumentation
    hook -- this function does not read or interpret it."""

    return run_ga(scenario, config, stats=stats)
