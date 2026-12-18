"""Bank-account level manager: applies liquidity_rules to detect/log threshold breaches.
Re-exports is_before_cutoff from rules.cutoff_rules for convenience/backward-compat."""

from src.data.enums import EventType
from src.data.schemas import CashState, MarketScenario
from src.data.scenario import get_account
from src.rules.cutoff_rules import is_before_cutoff  # noqa: F401 (re-exported)
from src.rules.liquidity_rules import compute_threshold_penalty, shortfall as _shortfall
from src.simulation.ledger import Ledger


def check_threshold(
    scenario: MarketScenario, state: CashState, account_id: str, time: int, ledger: Ledger
) -> float:
    """Returns the penalty (>= 0) incurred if the account is below its minimum threshold
    at this point in time. Logs THRESHOLD_BREACH / PENALTY_APPLIED events when breached."""

    account = get_account(scenario, account_id)
    balance = state.balances[account_id]
    if balance >= account.min_threshold:
        return 0.0

    shortfall = _shortfall(account, balance)
    penalty = compute_threshold_penalty(account, balance)
    ledger.log(
        time,
        EventType.THRESHOLD_BREACH,
        account_id=account_id,
        bank_id=account.bank_id,
        currency=account.currency,
        amount=shortfall,
        description=f"Balance below minimum threshold by {shortfall:,.2f}",
    )
    ledger.log(
        time,
        EventType.PENALTY_APPLIED,
        account_id=account_id,
        bank_id=account.bank_id,
        currency=account.currency,
        amount=penalty,
        description="Threshold breach penalty",
    )
    return penalty
