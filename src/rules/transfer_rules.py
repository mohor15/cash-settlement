"""Pure transfer-fee calculation. No state, no side effects."""

from src.data.schemas import TransferRule


def compute_transfer_cost(rule: TransferRule, amount: float) -> float:
    return rule.cost_flat + amount * rule.cost_bps / 10_000.0
