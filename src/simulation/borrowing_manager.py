"""Borrowing facility mechanics.

Accounting convention (documented once here, mirrored in lending_manager.py):
financing cost/income (the bps rate) is treated as an economic P&L item recorded on the
BORROWED/LENT ledger events, NOT netted into the cash balance same-day -- only the
principal moves cash immediately. This separates "did we manage cash well" (balances,
thresholds) from "what did financing cost us" (bps economics), which is what the
fitness engine ultimately scores from SimulationMetrics.

Positions are tracked internally (BorrowPosition) but a chromosome never references a
position directly -- REPAY genes address a (facility_id, account_id, amount) tuple, and
repayment is applied FIFO across that pair's open positions. This keeps the chromosome
representation free of simulator-generated IDs.
"""

from src.data.enums import EventType
from src.data.schemas import BorrowPosition, CashState, MarketScenario, PendingCredit
from src.data.scenario import get_account, get_borrowing_facility
from src.rules.borrowing_rules import compute_borrow_cost, is_amount_within_limits
from src.rules.counterparty_rules import bank_exposure, is_within_exposure_limit
from src.rules.cutoff_rules import is_before_cutoff
from src.simulation.ledger import Ledger


def process_borrow(
    scenario: MarketScenario,
    state: CashState,
    ledger: Ledger,
    time: int,
    facility_id: str,
    account_id: str,
    amount: float,
) -> bool:
    facility = get_borrowing_facility(scenario, facility_id)
    account = get_account(scenario, account_id)

    if not facility.available or amount <= 0:
        return False
    if account.currency != facility.currency:
        return False
    if not is_before_cutoff(scenario, facility.currency, time):
        ledger.log(time, EventType.CUTOFF_REACHED, account_id=account_id, currency=facility.currency,
                    amount=amount, description=f"Borrow rejected: {facility.currency} cutoff passed")
        return False
    outstanding = state.borrow_used.get(facility_id, 0.0)
    if not is_amount_within_limits(facility, amount, outstanding):
        ledger.log(time, EventType.ACTION_REJECTED, account_id=account_id, bank_id=facility.bank_id,
                    currency=facility.currency, amount=amount,
                    description=f"Borrow rejected: facility {facility_id} capacity exceeded "
                                f"(outstanding {outstanding:,.2f} + requested {amount:,.2f} > "
                                f"max {facility.max_amount:,.2f})",
                    action_type="BORROW", facility_id=facility_id, reason="facility_capacity_exceeded")
        return False

    # --- Realism constraint 3: cumulative intraday draw cap ---------------------------- #
    drawn_today = state.borrow_drawn_today.get(facility_id, 0.0)
    if (
        scenario.realism.enable_borrow_draw_limits
        and facility.max_intraday_draw is not None
        and drawn_today + amount > facility.max_intraday_draw + 1e-6
    ):
        ledger.log(time, EventType.ACTION_REJECTED, account_id=account_id, bank_id=facility.bank_id,
                    currency=facility.currency, amount=amount,
                    description=f"Borrow rejected: facility {facility_id} intraday draw limit exceeded "
                                f"(drawn {drawn_today:,.2f} + requested {amount:,.2f} > "
                                f"limit {facility.max_intraday_draw:,.2f})",
                    action_type="BORROW", facility_id=facility_id, reason="intraday_draw_limit_exceeded")
        return False

    # --- Realism constraint 4: per-counterparty aggregate exposure cap ---------------- #
    if scenario.realism.enable_counterparty_limits and not is_within_exposure_limit(
        scenario, state, facility.bank_id, amount
    ):
        ledger.log(time, EventType.ACTION_REJECTED, account_id=account_id, bank_id=facility.bank_id,
                    currency=facility.currency, amount=amount,
                    description=f"Borrow rejected: exposure to {facility.bank_id} would exceed limit "
                                f"(current {bank_exposure(scenario, state, facility.bank_id):,.2f} + "
                                f"requested {amount:,.2f})",
                    action_type="BORROW", facility_id=facility_id, reason="counterparty_exposure_exceeded")
        return False

    cost = compute_borrow_cost(facility, amount)
    position_id = f"{facility_id}:{account_id}:{len(state.borrow_positions)}"

    # Constraint 1/3: principal reaches the account after the facility's processing delay.
    delay = facility.processing_delay_minutes if scenario.realism.enable_processing_delays else 0
    funds_available_time = time + max(0, delay)
    if delay > 0:
        state._pending_seq += 1
        state.pending_credits.append(PendingCredit(
            available_time=funds_available_time, account_id=account_id, amount=amount,
            kind="BORROW_DRAWDOWN", seq=state._pending_seq, origin_time=time,
            metadata={"currency": facility.currency, "facility_id": facility_id, "bank_id": facility.bank_id},
        ))
    else:
        state.balances[account_id] += amount

    state.borrow_used[facility_id] = outstanding + amount
    state.borrow_drawn_today[facility_id] = drawn_today + amount
    state.borrow_positions.append(
        BorrowPosition(
            position_id=position_id,
            facility_id=facility_id,
            bank_id=facility.bank_id,
            account_id=account_id,
            currency=facility.currency,
            principal=amount,
            rate_bps=facility.rate_bps,
            borrow_time=time,
        )
    )
    ledger.log(
        time, EventType.BORROWED, account_id=account_id, bank_id=facility.bank_id,
        currency=facility.currency, amount=amount,
        description=f"Borrowed {amount:,.2f} from {facility.bank_id} @ {facility.rate_bps}bps"
                    + (f" (funds available t={funds_available_time})" if delay > 0 else ""),
        cost=cost, facility_id=facility_id, rate_bps=facility.rate_bps,
        funds_available_time=funds_available_time,
    )
    return True


def outstanding_borrow(state: CashState, facility_id: str, account_id: str) -> float:
    return sum(
        p.principal for p in state.borrow_positions
        if p.facility_id == facility_id and p.account_id == account_id and not p.repaid
    )


def process_repay(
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
    facility = get_borrowing_facility(scenario, facility_id)
    if not is_before_cutoff(scenario, facility.currency, time):
        ledger.log(time, EventType.CUTOFF_REACHED, account_id=account_id, currency=facility.currency,
                    amount=amount, description="Repay rejected: currency cutoff passed")
        return False

    open_positions = [
        p for p in state.borrow_positions
        if p.facility_id == facility_id and p.account_id == account_id and not p.repaid
    ]
    outstanding = sum(p.principal for p in open_positions)
    repay_amount = min(amount, outstanding)
    if repay_amount <= 0:
        ledger.log(time, EventType.ACTION_REJECTED, account_id=account_id, bank_id=facility.bank_id,
                    currency=facility.currency, amount=amount,
                    description=f"Repay rejected: nothing outstanding on facility {facility_id} for "
                                f"{account_id} (requested {amount:,.2f})",
                    action_type="REPAY", facility_id=facility_id, reason="nothing_outstanding")
        return False
    if state.balances[account_id] < repay_amount - 1e-6:
        ledger.log(time, EventType.LIQUIDITY_SHORTAGE, account_id=account_id, currency=facility.currency,
                    amount=repay_amount, description="Insufficient funds to repay borrowing")
        return False

    remaining = repay_amount
    for position in sorted(open_positions, key=lambda p: p.borrow_time):
        if remaining <= 1e-9:
            break
        take = min(position.principal, remaining)
        position.principal -= take
        remaining -= take
        if position.principal <= 1e-6:
            position.repaid = True

    state.balances[account_id] -= repay_amount
    state.borrow_used[facility_id] = max(0.0, state.borrow_used.get(facility_id, 0.0) - repay_amount)
    ledger.log(
        time, EventType.BORROW_REPAID, account_id=account_id, bank_id=facility.bank_id,
        currency=facility.currency, amount=repay_amount,
        description=f"Repaid {repay_amount:,.2f} on facility {facility_id}", facility_id=facility_id,
    )
    return True
