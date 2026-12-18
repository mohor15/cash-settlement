"""Lending facility mechanics -- see borrowing_manager.py for the accounting convention
(principal moves cash immediately, bps income is a P&L item on the ledger event) and for
why WITHDRAW_LENDING addresses a (facility_id, account_id, amount) tuple rather than a
simulator-generated position id, consuming open positions FIFO."""

from src.data.enums import EventType
from src.data.schemas import CashState, LendPosition, MarketScenario
from src.data.scenario import get_account, get_lending_facility
from src.rules.counterparty_rules import bank_exposure, is_within_exposure_limit
from src.rules.cutoff_rules import is_before_cutoff
from src.rules.lending_rules import compute_lend_income, is_amount_within_limits
from src.simulation.ledger import Ledger


def process_lend(
    scenario: MarketScenario,
    state: CashState,
    ledger: Ledger,
    time: int,
    facility_id: str,
    account_id: str,
    amount: float,
) -> bool:
    facility = get_lending_facility(scenario, facility_id)
    account = get_account(scenario, account_id)

    if not facility.available or amount <= 0:
        return False
    if account.currency != facility.currency:
        return False
    if not is_before_cutoff(scenario, facility.currency, time):
        ledger.log(time, EventType.CUTOFF_REACHED, account_id=account_id, currency=facility.currency,
                    amount=amount, description=f"Lend rejected: {facility.currency} cutoff passed")
        return False
    outstanding = state.lend_used.get(facility_id, 0.0)
    if not is_amount_within_limits(facility, amount, outstanding):
        ledger.log(time, EventType.ACTION_REJECTED, account_id=account_id, bank_id=facility.bank_id,
                    currency=facility.currency, amount=amount,
                    description=f"Lend rejected: facility {facility_id} capacity exceeded "
                                f"(outstanding {outstanding:,.2f} + requested {amount:,.2f} > "
                                f"max {facility.max_amount:,.2f})",
                    action_type="LEND", facility_id=facility_id, reason="facility_capacity_exceeded")
        return False
    if state.balances[account_id] < amount - 1e-6:
        ledger.log(time, EventType.LIQUIDITY_SHORTAGE, account_id=account_id, currency=facility.currency,
                    amount=amount, description="Insufficient funds to lend")
        return False

    # --- Realism constraint 4: per-counterparty aggregate exposure cap ---------------- #
    if scenario.realism.enable_counterparty_limits and not is_within_exposure_limit(
        scenario, state, facility.bank_id, amount
    ):
        ledger.log(time, EventType.ACTION_REJECTED, account_id=account_id, bank_id=facility.bank_id,
                    currency=facility.currency, amount=amount,
                    description=f"Lend rejected: exposure to {facility.bank_id} would exceed limit "
                                f"(current {bank_exposure(scenario, state, facility.bank_id):,.2f} + "
                                f"requested {amount:,.2f})",
                    action_type="LEND", facility_id=facility_id, reason="counterparty_exposure_exceeded")
        return False

    income = compute_lend_income(facility, amount)
    position_id = f"{facility_id}:{account_id}:{len(state.lend_positions)}"
    state.balances[account_id] -= amount
    state.lend_used[facility_id] = outstanding + amount
    state.lend_positions.append(
        LendPosition(
            position_id=position_id,
            facility_id=facility_id,
            bank_id=facility.bank_id,
            account_id=account_id,
            currency=facility.currency,
            principal=amount,
            rate_bps=facility.rate_bps,
            lend_time=time,
        )
    )
    ledger.log(
        time, EventType.LENT, account_id=account_id, bank_id=facility.bank_id,
        currency=facility.currency, amount=amount,
        description=f"Lent {amount:,.2f} to {facility.bank_id} @ {facility.rate_bps}bps",
        income=income, facility_id=facility_id, rate_bps=facility.rate_bps,
    )
    return True


def outstanding_lend(state: CashState, facility_id: str, account_id: str) -> float:
    return sum(
        p.principal for p in state.lend_positions
        if p.facility_id == facility_id and p.account_id == account_id and not p.withdrawn
    )


def process_withdraw_lending(
    scenario: MarketScenario,
    state: CashState,
    ledger: Ledger,
    time: int,
    facility_id: str,
    account_id: str,
    amount: float,
) -> bool:
    if amount <= 0:
        return False
    facility = get_lending_facility(scenario, facility_id)
    if not is_before_cutoff(scenario, facility.currency, time):
        ledger.log(time, EventType.CUTOFF_REACHED, account_id=account_id, currency=facility.currency,
                    amount=amount, description="Lending withdrawal rejected: currency cutoff passed")
        return False

    open_positions = [
        p for p in state.lend_positions
        if p.facility_id == facility_id and p.account_id == account_id and not p.withdrawn
    ]
    outstanding = sum(p.principal for p in open_positions)
    withdraw_amount = min(amount, outstanding)
    if withdraw_amount <= 0:
        ledger.log(time, EventType.ACTION_REJECTED, account_id=account_id, bank_id=facility.bank_id,
                    currency=facility.currency, amount=amount,
                    description=f"Withdrawal rejected: nothing outstanding on facility {facility_id} for "
                                f"{account_id} (requested {amount:,.2f})",
                    action_type="WITHDRAW_LENDING", facility_id=facility_id, reason="nothing_outstanding")
        return False

    remaining = withdraw_amount
    for position in sorted(open_positions, key=lambda p: p.lend_time):
        if remaining <= 1e-9:
            break
        take = min(position.principal, remaining)
        position.principal -= take
        remaining -= take
        if position.principal <= 1e-6:
            position.withdrawn = True

    state.balances[account_id] += withdraw_amount
    state.lend_used[facility_id] = max(0.0, state.lend_used.get(facility_id, 0.0) - withdraw_amount)
    ledger.log(
        time, EventType.LENDING_REPAID, account_id=account_id, bank_id=facility.bank_id,
        currency=facility.currency, amount=withdraw_amount,
        description=f"Withdrew {withdraw_amount:,.2f} from facility {facility_id}", facility_id=facility_id,
    )
    return True
