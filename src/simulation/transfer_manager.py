"""Inter-account transfer mechanics (same-currency only; cross-currency movement goes
through fx_engine.py). Transfer fees ARE deducted from cash immediately, unlike the
financing bps in borrowing/lending_manager.py, because a transfer fee is a real
settlement-fee debit rather than an accrual."""

from src.data.enums import EventType
from src.data.schemas import CashState, MarketScenario
from src.data.scenario import find_transfer_rule, get_account
from src.rules.cutoff_rules import is_before_cutoff
from src.rules.transfer_rules import compute_transfer_cost
from src.simulation.ledger import Ledger


def process_transfer(
    scenario: MarketScenario,
    state: CashState,
    ledger: Ledger,
    time: int,
    source_account_id: str,
    dest_account_id: str,
    amount: float,
) -> bool:
    if amount <= 0 or source_account_id == dest_account_id:
        return False
    source = get_account(scenario, source_account_id)
    dest = get_account(scenario, dest_account_id)
    if source.currency != dest.currency:
        return False
    rule = find_transfer_rule(scenario, source_account_id, dest_account_id)
    if rule is None:
        ledger.log(time, EventType.ACTION_REJECTED, account_id=source_account_id, currency=source.currency,
                    amount=amount,
                    description=f"Transfer rejected: no transfer rule from {source_account_id} to "
                                f"{dest_account_id}",
                    action_type="TRANSFER", reason="no_transfer_rule")
        return False
    if not is_before_cutoff(scenario, source.currency, time):
        ledger.log(time, EventType.CUTOFF_REACHED, account_id=source_account_id, currency=source.currency,
                    amount=amount, description=f"Transfer rejected: {source.currency} cutoff passed")
        return False

    cost = compute_transfer_cost(rule, amount)
    if state.balances[source_account_id] < amount + cost - 1e-6:
        ledger.log(time, EventType.LIQUIDITY_SHORTAGE, account_id=source_account_id, currency=source.currency,
                    amount=amount, description="Insufficient funds to transfer")
        return False

    state.balances[source_account_id] -= (amount + cost)
    state.balances[dest_account_id] += amount
    ledger.log(
        time, EventType.TRANSFER, account_id=source_account_id, bank_id=source.bank_id,
        currency=source.currency, amount=amount,
        description=f"Transferred {amount:,.2f} {source.currency} to {dest_account_id}",
        cost=cost, dest_account_id=dest_account_id,
    )
    return True
