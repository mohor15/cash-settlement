"""Read-only lookup helpers over a frozen MarketScenario.

These are pure functions (no mutation, no caching of mutable state) so they are safe to
call from any process on any copy of the scenario.
"""

from typing import Optional

from src.data.enums import CurrencyCode
from src.data.schemas import (
    BankAccount,
    BorrowingFacility,
    CounterpartyLimit,
    CutoffRule,
    FXRate,
    LendingFacility,
    MarketScenario,
    SettlementObligation,
    TransferRule,
)


def get_account(scenario: MarketScenario, account_id: str) -> BankAccount:
    for acc in scenario.accounts:
        if acc.account_id == account_id:
            return acc
    raise KeyError(f"Unknown account_id: {account_id}")


def get_obligation(scenario: MarketScenario, obligation_id: str) -> SettlementObligation:
    for ob in scenario.obligations:
        if ob.obligation_id == obligation_id:
            return ob
    raise KeyError(f"Unknown obligation_id: {obligation_id}")


def get_borrowing_facility(scenario: MarketScenario, facility_id: str) -> BorrowingFacility:
    for bf in scenario.borrowing_facilities:
        if bf.facility_id == facility_id:
            return bf
    raise KeyError(f"Unknown borrowing facility_id: {facility_id}")


def get_lending_facility(scenario: MarketScenario, facility_id: str) -> LendingFacility:
    for lf in scenario.lending_facilities:
        if lf.facility_id == facility_id:
            return lf
    raise KeyError(f"Unknown lending facility_id: {facility_id}")


def accounts_for_bank(scenario: MarketScenario, bank_id: str) -> tuple[BankAccount, ...]:
    return tuple(a for a in scenario.accounts if a.bank_id == bank_id)


def accounts_for_currency(scenario: MarketScenario, currency: CurrencyCode) -> tuple[BankAccount, ...]:
    return tuple(a for a in scenario.accounts if a.currency == currency)


def borrowing_facilities_for_currency(
    scenario: MarketScenario, currency: CurrencyCode
) -> tuple[BorrowingFacility, ...]:
    return tuple(f for f in scenario.borrowing_facilities if f.currency == currency and f.available)


def lending_facilities_for_currency(
    scenario: MarketScenario, currency: CurrencyCode
) -> tuple[LendingFacility, ...]:
    return tuple(f for f in scenario.lending_facilities if f.currency == currency and f.available)


def find_transfer_rule(
    scenario: MarketScenario, source_account_id: str, dest_account_id: str
) -> Optional[TransferRule]:
    for tr in scenario.transfer_rules:
        if tr.source_account_id == source_account_id and tr.dest_account_id == dest_account_id and tr.available:
            return tr
    return None


def find_fx_rate(
    scenario: MarketScenario, currency_from: CurrencyCode, currency_to: CurrencyCode
) -> Optional[FXRate]:
    for fx in scenario.fx_rates:
        if fx.currency_from == currency_from and fx.currency_to == currency_to:
            return fx
    return None


def get_cutoff(scenario: MarketScenario, currency: CurrencyCode) -> int:
    for c in scenario.cutoff_rules:
        if c.currency == currency:
            return c.cutoff_time
    return scenario.end_time


# --------------------------------------------------------------------------- #
# Realism-constraint lookups (see src/data/schemas.py::RealismConfig). Each returns a
# "no constraint" value when the feature is disabled or unconfigured, so callers can use
# them unconditionally.
# --------------------------------------------------------------------------- #


def counterparty_limit_for_bank(scenario: MarketScenario, bank_id: str) -> Optional[CounterpartyLimit]:
    if not scenario.realism.enable_counterparty_limits:
        return None
    for lim in scenario.counterparty_limits:
        if lim.bank_id == bank_id:
            return lim
    return None


def effective_release_deadline(scenario: MarketScenario, obligation: SettlementObligation) -> int:
    """The last minute `obligation` may be released, for GA-window bounding purposes.

    Equals the pre-existing `min(deadline, hard_cutoff)` bound EXACTLY, and additionally
    tightens to `rail_cutoff` only when realism.enable_payment_rail_cutoffs is True and a
    rail_cutoff is set. With rail cutoffs off this returns the identical value repair()
    and random_obligation_gene() already used, so GA behaviour is unchanged. (The
    per-currency CutoffRule is intentionally NOT folded in here -- it never was, and it
    is still enforced at simulation time by settlement_manager.try_settle.)"""

    bound = min(obligation.deadline, obligation.hard_cutoff)
    if scenario.realism.enable_payment_rail_cutoffs and obligation.rail_cutoff is not None:
        bound = min(bound, obligation.rail_cutoff)
    return bound
