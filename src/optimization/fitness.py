"""Centralized fitness formula: the ONLY place that turns SimulationMetrics into a
single fitness score. Nothing in src/simulation/ scores anything -- it only measures.

fitness = -(cost terms) + (income/efficiency terms) - hard_violation_penalty * violations

Weights are centralized constants below so the whole economic model lives in one place
and can be tuned without touching the simulator or the GA.
"""

from src.data.schemas import GAConfig, SimulationMetrics

# Cost-side weights (all >= 0; applied as subtractions)
W_BORROWING_COST = 1.0
W_THRESHOLD_PENALTY = 1.0
W_TRANSFER_COST = 1.0
W_FX_COST = 1.0
W_LIQUIDITY_SHORTFALL = 0.5
W_IDLE_CASH = 0.02  # small opportunity-cost weight on cash left idle at day end
W_REJECTED_ACTION = 1_000.0  # small flat nudge per no-op action (nothing to repay/withdraw,
# facility capacity exceeded, etc). Deliberately NOT hard_violation_penalty-sized: a wasted
# gene isn't a business-rule violation, just wasted optimization potential -- this only
# needs to be large enough to create gradient pressure away from no-op genes across
# generations, not to override real economic tradeoffs or act as a second hard constraint.

# Benefit-side weights (all >= 0; applied as additions)
W_LENDING_INCOME = 1.0
W_CASH_UTILIZATION = 500_000.0  # cash_utilization is a 0..1 ratio; scale to be comparable to cost terms


def compute_fitness(metrics: SimulationMetrics, config: GAConfig) -> tuple[float, bool]:
    """Returns (fitness, feasible). feasible=False whenever any hard constraint was
    violated (an obligation went unfunded past its cutoff) -- such chromosomes are
    still assigned a (very low) finite fitness so the GA can still rank "less bad"
    infeasible chromosomes against each other, rather than treating them as equal."""

    cost = (
        W_BORROWING_COST * metrics.total_borrowing_cost
        + W_THRESHOLD_PENALTY * metrics.threshold_penalties
        + W_TRANSFER_COST * metrics.transfer_cost
        + W_FX_COST * metrics.fx_cost
        + W_LIQUIDITY_SHORTFALL * metrics.liquidity_shortfall
        + W_IDLE_CASH * metrics.idle_cash
        + W_REJECTED_ACTION * metrics.number_of_rejected_actions
    )
    benefit = (
        W_LENDING_INCOME * metrics.total_lending_income
        + W_CASH_UTILIZATION * metrics.cash_utilization
    )

    violations = metrics.hard_constraint_violations
    feasible = violations == 0

    fitness = benefit - cost - config.hard_violation_penalty * violations
    return fitness, feasible
