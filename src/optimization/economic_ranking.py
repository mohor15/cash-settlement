"""Economic (P&L) ranking for GA v2.

This module is a pure, additive helper. It is used ONLY when `run_ga(..., economic_mode=True)`
is requested; the default GA v1 path never imports or calls it, so v1 behaviour is
unchanged. It replaces `fitness` as the *ordering key* used by `_update_best`, elite
sorting and tournament selection when economic mode is on -- `fitness` itself
(src/optimization/fitness.py) is left completely intact and remains available as a
diagnostic.

Economic P&L (exact, no idle_cash / cash_utilization / rejected_actions / liquidity_shortfall):

    pnl = lending_income - borrowing_cost - transfer_cost - fx_cost - threshold_penalties

Feasible iff:

    settlement_obligations_met == n_obligations   AND   hard_constraint_violations == 0

Ranking (higher tuple wins; feasible ALWAYS beats infeasible because 1 > 0 short-circuits):

    FEASIBLE   -> (1, pnl)
    INFEASIBLE -> (0, settlement_obligations_met, -hard_constraint_violations,
                     -liquidity_shortfall, -threshold_penalties)

The infeasible tuple contains liquidity_shortfall and threshold_penalties ONLY to guide
the search toward feasibility (both negated: more shortfall / bigger breach => lower
rank). They can never lift an infeasible candidate into the feasible tier. There is no
arbitrary soft penalty constant anywhere.
"""

from __future__ import annotations

from src.data.schemas import Chromosome, FitnessResult, SimulationMetrics

DEFAULT_N_OBLIGATIONS = 5


def pnl(metrics: SimulationMetrics) -> float:
    """Exact economic P&L. See module docstring."""
    return (
        metrics.total_lending_income
        - metrics.total_borrowing_cost
        - metrics.transfer_cost
        - metrics.fx_cost
        - metrics.threshold_penalties
    )


def is_feasible(metrics: SimulationMetrics, n_obligations: int = DEFAULT_N_OBLIGATIONS) -> bool:
    """Strict feasibility: every obligation settled AND zero hard-constraint violations."""
    return (
        metrics.settlement_obligations_met == n_obligations
        and metrics.hard_constraint_violations == 0
    )


def rank_key(fitness_result: FitnessResult, n_obligations: int = DEFAULT_N_OBLIGATIONS) -> tuple:
    """Feasibility-first / P&L-first ordering key. Higher is better.

    Tuple comparison decides on the first element: (1, ...) always beats (0, ...), so no
    infeasible candidate can ever outrank a feasible one regardless of the remaining
    fields. Within a tier the remaining fields order by P&L (feasible) or by
    constraint-satisfaction progress (infeasible)."""
    m = fitness_result.metrics
    if is_feasible(m, n_obligations):
        return (1, pnl(m))
    return (
        0,
        m.settlement_obligations_met,
        -m.hard_constraint_violations,
        -m.liquidity_shortfall,
        -m.threshold_penalties,
    )


def genotype_key(chromosome: Chromosome) -> tuple:
    """Exact-identity key of a whole chromosome (obligation genes + action genes).

    Two chromosomes have the same genotype_key iff every field of every gene is exactly
    equal (bit-exact for the float `amount_fraction`). Used by the GA v2 diversity guard
    and the per-generation `distinct_genotype_count`."""
    ob = tuple((d.obligation_id, d.execute_time) for d in chromosome.obligation_genes)
    ac = tuple(
        (g.enabled, g.action_type, g.time_slot, g.our_account_id, g.counterparty_id, g.amount_fraction)
        for g in chromosome.action_genes
    )
    return (ob, ac)
