"""Pure minimum-threshold penalty calculation. No state, no side effects."""

from src.data.schemas import BankAccount


def shortfall(account: BankAccount, balance: float) -> float:
    return max(0.0, account.min_threshold - balance)


def compute_threshold_penalty(account: BankAccount, balance: float) -> float:
    return shortfall(account, balance) * account.threshold_penalty_rate_bps / 10_000.0
