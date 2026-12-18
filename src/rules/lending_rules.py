"""Pure lending-facility feasibility/income predicates. No state, no side effects."""

from src.data.schemas import LendingFacility


def is_amount_within_limits(facility: LendingFacility, amount: float, outstanding: float) -> bool:
    if amount <= 0 or amount < facility.min_amount:
        return False
    return outstanding + amount <= facility.max_amount + 1e-6


def compute_lend_income(facility: LendingFacility, amount: float) -> float:
    return amount * facility.rate_bps / 10_000.0
