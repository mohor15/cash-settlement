"""Per-simulation mutable state construction.

`build_initial_state` is the ONLY place a `CashState` is constructed. Every simulation
run calls this fresh -- state is never reused or shared between chromosome evaluations.
"""

from src.data.enums import ObligationStatus
from src.data.schemas import CashState, MarketScenario


def build_initial_state(scenario: MarketScenario) -> CashState:
    balances = {acc.account_id: acc.opening_balance for acc in scenario.accounts}
    obligation_status = {ob.obligation_id: ObligationStatus.PENDING for ob in scenario.obligations}
    return CashState(
        time=scenario.start_time,
        balances=balances,
        borrow_positions=[],
        lend_positions=[],
        obligation_status=obligation_status,
        borrow_used={f.facility_id: 0.0 for f in scenario.borrowing_facilities},
        lend_used={f.facility_id: 0.0 for f in scenario.lending_facilities},
        pending_credits=[],
        borrow_drawn_today={f.facility_id: 0.0 for f in scenario.borrowing_facilities},
        _pending_seq=0,
    )
