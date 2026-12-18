"""Settlement obligation release logic: window, cutoff, dependency, and funding checks.

Hard-constraint invariant: once an obligation passes its own hard_cutoff/deadline OR its
currency's cutoff without being settled, it becomes UNFUNDED_AT_CUTOFF permanently -- it
must never transition back to SETTLED later, even if cash subsequently becomes
available. That permanence is what makes the cutoff a genuine hard constraint.
"""

from src.data.enums import EventType, ObligationStatus
from src.data.schemas import CashState, MarketScenario, SettlementObligation
from src.data.scenario import effective_release_deadline, get_account
from src.rules.cutoff_rules import is_before_cutoff
from src.simulation.dependency_graph import is_executable
from src.simulation.ledger import Ledger


def try_settle(
    scenario: MarketScenario,
    state: CashState,
    ledger: Ledger,
    time: int,
    obligation: SettlementObligation,
) -> bool:
    """Attempts to release `obligation` at `time`. Returns True if settled (now or
    previously). Terminal states (SETTLED, UNFUNDED_AT_CUTOFF) are sticky."""

    status = state.obligation_status[obligation.obligation_id]
    if status == ObligationStatus.SETTLED:
        return True
    if status == ObligationStatus.UNFUNDED_AT_CUTOFF:
        return False

    if time < obligation.earliest_time:
        return False

    # `effective_release_deadline` == min(hard_cutoff, deadline) exactly, unless
    # realism.enable_payment_rail_cutoffs is on and this obligation has a rail_cutoff, in
    # which case that (constraint 2) tightens the bound. The per-currency CutoffRule is
    # still checked separately, as before.
    effective_cutoff = effective_release_deadline(scenario, obligation)
    rail_binding = (
        scenario.realism.enable_payment_rail_cutoffs
        and obligation.rail_cutoff is not None
        and time > obligation.rail_cutoff
        and obligation.rail_cutoff <= min(obligation.hard_cutoff, obligation.deadline)
    )
    past_cutoff = time > effective_cutoff or not is_before_cutoff(scenario, obligation.currency, time)

    _rail = " (payment-rail cutoff)" if rail_binding else ""

    if not is_executable(obligation, state):
        if past_cutoff:
            _mark_unfunded(scenario, state, ledger, time, obligation, "dependency not yet settled" + _rail)
        return False

    if state.balances[obligation.account_id] < obligation.amount - 1e-6:
        if past_cutoff:
            _mark_unfunded(scenario, state, ledger, time, obligation, "insufficient funds" + _rail)
        else:
            ledger.log(time, EventType.LIQUIDITY_SHORTAGE, account_id=obligation.account_id,
                        currency=obligation.currency, amount=obligation.amount,
                        description=f"Cannot yet fund obligation {obligation.obligation_id}")
        return False

    if past_cutoff:
        # Funds are available, but the release window has closed -- the cutoff itself is
        # the hard constraint, not fund availability.
        reason = "payment-rail cutoff passed before release" if rail_binding else "cutoff passed before funds available"
        _mark_unfunded(scenario, state, ledger, time, obligation, reason)
        return False

    account = get_account(scenario, obligation.account_id)
    state.balances[obligation.account_id] -= obligation.amount
    state.obligation_status[obligation.obligation_id] = ObligationStatus.SETTLED
    ledger.log(
        time, EventType.SETTLEMENT_RELEASED, account_id=obligation.account_id, bank_id=account.bank_id,
        currency=obligation.currency, amount=obligation.amount,
        description=f"Settled obligation {obligation.obligation_id}", obligation_id=obligation.obligation_id,
    )
    return True


def _mark_unfunded(
    scenario: MarketScenario,
    state: CashState,
    ledger: Ledger,
    time: int,
    obligation: SettlementObligation,
    reason: str,
) -> None:
    state.obligation_status[obligation.obligation_id] = ObligationStatus.UNFUNDED_AT_CUTOFF
    ledger.log(
        time, EventType.CUTOFF_REACHED, account_id=obligation.account_id, currency=obligation.currency,
        amount=obligation.amount, description=f"Obligation {obligation.obligation_id} unfunded: {reason}",
        obligation_id=obligation.obligation_id,
    )
    ledger.log(
        time, EventType.SETTLEMENT_BLOCKED, account_id=obligation.account_id, currency=obligation.currency,
        amount=obligation.amount, description=f"Obligation {obligation.obligation_id} blocked: {reason}",
        obligation_id=obligation.obligation_id,
    )
