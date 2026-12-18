"""Pure counterparty-exposure predicates (constraint 4). No state mutation, no side
effects -- mirrors the style of borrowing_rules.py / lending_rules.py.

Exposure model (deliberately simple, as specified for this prototype): a bank's
exposure is the gross sum of

  * principal we currently owe that bank   (outstanding BORROW from its facilities), and
  * principal that bank currently owes us  (outstanding LEND to its facilities).

That is `sum(state.borrow_used[f]) + sum(state.lend_used[f])` over every facility whose
`bank_id` matches. No haircuts, no netting, no potential-future-exposure add-on -- those
would be "financially complex exposure calculations" explicitly out of scope here.

`bank_exposure` is used both live by the simulator (to reject an over-limit BORROW/LEND
before it executes) and independently by the Validation & Risk agent (to replay peak
exposure per bank from the event log and flag any breach).
"""

from src.data.schemas import CashState, MarketScenario


def _facility_ids_for_bank(scenario: MarketScenario, bank_id: str) -> tuple[set, set]:
    borrow_ids = {f.facility_id for f in scenario.borrowing_facilities if f.bank_id == bank_id}
    lend_ids = {f.facility_id for f in scenario.lending_facilities if f.bank_id == bank_id}
    return borrow_ids, lend_ids


def bank_exposure(scenario: MarketScenario, state: CashState, bank_id: str) -> float:
    """Current gross outstanding exposure (borrow-from + lend-to) against `bank_id`."""

    borrow_ids, lend_ids = _facility_ids_for_bank(scenario, bank_id)
    borrow = sum(state.borrow_used.get(fid, 0.0) for fid in borrow_ids)
    lend = sum(state.lend_used.get(fid, 0.0) for fid in lend_ids)
    return borrow + lend


def is_within_exposure_limit(
    scenario: MarketScenario, state: CashState, bank_id: str, additional_amount: float
) -> bool:
    """True if taking on `additional_amount` more exposure to `bank_id` would stay at or
    under its configured CounterpartyLimit. Always True when counterparty limits are
    disabled or this bank has no configured limit."""

    from src.data.scenario import counterparty_limit_for_bank

    limit = counterparty_limit_for_bank(scenario, bank_id)
    if limit is None:
        return True
    return bank_exposure(scenario, state, bank_id) + max(0.0, additional_amount) <= limit.max_exposure + 1e-6
