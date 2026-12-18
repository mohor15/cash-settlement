"""Cross-currency conversion between two of our own accounts.

The conversion fee is taken out of the converted (destination-currency) amount. Fees
across different currencies are summed nominally into a single `fx_cost` metric for
simplicity/reporting -- a known simplification documented in metrics.py and the README,
acceptable for a single-desk prototype where FX cost is a secondary objective term.
"""

from src.data.enums import EventType
from src.data.schemas import CashState, MarketScenario, PendingCredit
from src.data.scenario import find_fx_rate, get_account
from src.rules.cutoff_rules import is_before_cutoff
from src.simulation.ledger import Ledger


def process_fx_convert(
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
    if source.currency == dest.currency:
        return False
    fx = find_fx_rate(scenario, source.currency, dest.currency)
    if fx is None:
        ledger.log(time, EventType.ACTION_REJECTED, account_id=source_account_id, currency=source.currency,
                    amount=amount,
                    description=f"FX conversion rejected: no rate from {source.currency} to {dest.currency}",
                    action_type="FX_CONVERT", reason="no_fx_rate")
        return False
    if not is_before_cutoff(scenario, source.currency, time) or not is_before_cutoff(
        scenario, dest.currency, time
    ):
        ledger.log(time, EventType.CUTOFF_REACHED, account_id=source_account_id, currency=source.currency,
                    amount=amount, description="FX conversion rejected: currency cutoff passed")
        return False

    # --- Realism constraint 5: maximum notional per FX route -------------------------- #
    if (
        scenario.realism.enable_fx_notional_limits
        and fx.max_notional is not None
        and amount > fx.max_notional + 1e-6
    ):
        ledger.log(time, EventType.ACTION_REJECTED, account_id=source_account_id, currency=source.currency,
                    amount=amount,
                    description=f"FX conversion rejected: {source.currency}->{dest.currency} notional "
                                f"{amount:,.2f} exceeds route max {fx.max_notional:,.2f}",
                    action_type="FX_CONVERT", reason="fx_notional_limit_exceeded")
        return False

    if state.balances[source_account_id] < amount - 1e-6:
        ledger.log(time, EventType.LIQUIDITY_SHORTAGE, account_id=source_account_id, currency=source.currency,
                    amount=amount, description="Insufficient funds to convert")
        return False

    converted_gross = amount * fx.rate
    cost = converted_gross * fx.cost_bps / 10_000.0
    converted_net = converted_gross - cost

    # Source is always debited at execution time. Constraint 1/5: the converted amount
    # reaches the destination only after the route's settlement delay.
    state.balances[source_account_id] -= amount
    delay = fx.settlement_delay_minutes if scenario.realism.enable_processing_delays else 0
    funds_available_time = time + max(0, delay)
    if delay > 0:
        state._pending_seq += 1
        state.pending_credits.append(PendingCredit(
            available_time=funds_available_time, account_id=dest_account_id, amount=converted_net,
            kind="FX_SETTLEMENT", seq=state._pending_seq, origin_time=time,
            metadata={"currency": dest.currency, "source_account_id": source_account_id},
        ))
    else:
        state.balances[dest_account_id] += converted_net

    ledger.log(
        time, EventType.FX_CONVERSION, account_id=source_account_id, bank_id=source.bank_id,
        currency=source.currency, amount=amount,
        description=f"Converted {amount:,.2f} {source.currency} -> {converted_net:,.2f} {dest.currency}"
                    + (f" (available t={funds_available_time})" if delay > 0 else ""),
        cost=cost, dest_account_id=dest_account_id, dest_currency=dest.currency, converted_amount=converted_net,
        funds_available_time=funds_available_time,
    )
    return True
