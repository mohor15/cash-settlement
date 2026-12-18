"""Deterministic MarketScenario generator.

`generate_scenario(seed)` builds a single frozen `MarketScenario` and must be called
EXACTLY ONCE per experiment (see scripts/run_experiment.py). The same instance is then
reused, unmodified, for every chromosome evaluation and for the random baseline.

The scenario's core structure (banks, accounts, thresholds, the liquidity-shortage /
excess-cash story) is fixed so the demo always exhibits a genuine optimization problem;
a small set of secondary cash flows and flexible-obligation amounts are jittered by a
seed-local `random.Random(seed)` instance (never the global `random` module) so that
different seeds produce variation without ever touching shared/global RNG state --
important because scenario generation itself must stay safe to call independently of
any concurrently-running simulations.
"""

import dataclasses
import random
from typing import Optional

from src.data.enums import CurrencyCode
from src.data.schemas import (
    Bank,
    BankAccount,
    BorrowingFacility,
    CashFlow,
    CounterpartyLimit,
    Currency,
    CutoffRule,
    FXRate,
    LendingFacility,
    MarketScenario,
    RealismConfig,
    SettlementObligation,
    TransferRule,
)

DAY_START = 8 * 60  # 08:00
DAY_END = 18 * 60  # 18:00


def generate_scenario(seed: int, realism: Optional[RealismConfig] = None) -> MarketScenario:
    """Builds the frozen demo MarketScenario.

    `realism=None` (the default) produces the exact pre-realism scenario -- every new
    field on every dataclass stays at its inert default and `scenario.realism` is an
    all-False RealismConfig, so the whole pipeline behaves byte-for-byte as before.

    Passing a `RealismConfig` with one or more flags enabled additionally attaches
    illustrative demo values for JUST the enabled constraints (processing delays on the
    borrow facilities / FX routes, payment-rail cutoffs on two obligations, an intraday
    draw cap on bf_b, a Bank B counterparty exposure limit, FX route max-notionals) via
    `_apply_realism` below. Nothing else about the scenario changes.
    """

    rng = random.Random(seed)

    currencies = (
        Currency(CurrencyCode.USD, "US Dollar"),
        Currency(CurrencyCode.GBP, "British Pound"),
        Currency(CurrencyCode.INR, "Indian Rupee"),
        Currency(CurrencyCode.EUR, "Euro"),
    )

    banks = (
        Bank("bank_a", "Bank A"),
        Bank("bank_b", "Bank B"),
        Bank("bank_c", "Bank C"),
        Bank("bank_d", "Bank D"),
        Bank("bank_e", "Bank E"),
    )

    accounts = (
        BankAccount("acc_a_usd", "bank_a", CurrencyCode.USD, opening_balance=0.0,
                    min_threshold=100_000_000.0, threshold_penalty_rate_bps=50.0),
        BankAccount("acc_b_usd", "bank_b", CurrencyCode.USD, opening_balance=150_000_000.0,
                    min_threshold=50_000_000.0, threshold_penalty_rate_bps=40.0),
        BankAccount("acc_c_gbp", "bank_c", CurrencyCode.GBP, opening_balance=80_000_000.0,
                    min_threshold=30_000_000.0, threshold_penalty_rate_bps=45.0),
        BankAccount("acc_d_inr", "bank_d", CurrencyCode.INR, opening_balance=5_000_000_000.0,
                    min_threshold=1_000_000_000.0, threshold_penalty_rate_bps=30.0),
        BankAccount("acc_e_eur", "bank_e", CurrencyCode.EUR, opening_balance=40_000_000.0,
                    min_threshold=15_000_000.0, threshold_penalty_rate_bps=35.0),
    )

    def jitter(amount: float, pct: float = 0.1) -> float:
        return round(amount * (1.0 + rng.uniform(-pct, pct)), 2)

    # Core story flows (fixed): $200M available at 9:00, $300M due ~9:50, $200M inflow
    # at 14:00, plus a later inflow that opens an excess-cash / lending window.
    cash_flows = (
        CashFlow("cf1", "acc_a_usd", CurrencyCode.USD, 200_000_000.0, 540, "Morning USD inflow"),
        CashFlow("cf2", "acc_a_usd", CurrencyCode.USD, 200_000_000.0, 840, "Afternoon USD inflow"),
        CashFlow("cf3", "acc_a_usd", CurrencyCode.USD, 150_000_000.0, 900, "Late USD inflow (excess cash window)"),
        CashFlow("cf4", "acc_d_inr", CurrencyCode.INR, 800_000_000.0, 600, "INR trade inflow"),
        CashFlow("cf5", "acc_c_gbp", CurrencyCode.GBP, jitter(-10_000_000.0), 700, "GBP outflow"),
        CashFlow("cf6", "acc_e_eur", CurrencyCode.EUR, jitter(-5_000_000.0), 750, "EUR outflow"),
        CashFlow("cf7", "acc_b_usd", CurrencyCode.USD, jitter(-60_000_000.0), 660, "Bank B USD outflow"),
    )

    obligations = (
        SettlementObligation("ob_usd_1", "acc_a_usd", CurrencyCode.USD, 300_000_000.0,
                              earliest_time=540, deadline=600, hard_cutoff=600,
                              priority=1, flexible=True),
        SettlementObligation("ob_usd_2", "acc_a_usd", CurrencyCode.USD, jitter(50_000_000.0),
                              earliest_time=630, deadline=780, hard_cutoff=1050,
                              priority=2, flexible=True),
        SettlementObligation("ob_gbp_1", "acc_c_gbp", CurrencyCode.GBP, jitter(40_000_000.0),
                              earliest_time=600, deadline=900, hard_cutoff=990,
                              priority=3, flexible=True),
        SettlementObligation("ob_inr_1", "acc_d_inr", CurrencyCode.INR, 1_500_000_000.0,
                              earliest_time=900, deadline=960, hard_cutoff=960,
                              priority=2, flexible=True),
        SettlementObligation("ob_eur_1", "acc_e_eur", CurrencyCode.EUR, jitter(20_000_000.0),
                              earliest_time=700, deadline=1000, hard_cutoff=1020,
                              priority=3, flexible=True, depends_on=("ob_usd_2",)),
    )

    borrowing_facilities = (
        BorrowingFacility("bf_a", "bank_a", CurrencyCode.USD, rate_bps=2.2, max_amount=150_000_000.0),
        BorrowingFacility("bf_b", "bank_b", CurrencyCode.USD, rate_bps=3.0, max_amount=200_000_000.0),
        BorrowingFacility("bf_c", "bank_c", CurrencyCode.GBP, rate_bps=2.6, max_amount=100_000_000.0),
        BorrowingFacility("bf_d", "bank_d", CurrencyCode.INR, rate_bps=1.8, max_amount=2_000_000_000.0),
        BorrowingFacility("bf_e", "bank_e", CurrencyCode.EUR, rate_bps=2.4, max_amount=80_000_000.0),
    )

    lending_facilities = (
        LendingFacility("lf_a", "bank_a", CurrencyCode.USD, rate_bps=1.5, max_amount=150_000_000.0),
        LendingFacility("lf_b", "bank_b", CurrencyCode.USD, rate_bps=2.0, max_amount=150_000_000.0),
        LendingFacility("lf_c", "bank_c", CurrencyCode.GBP, rate_bps=1.2, max_amount=80_000_000.0),
        LendingFacility("lf_d", "bank_d", CurrencyCode.INR, rate_bps=1.0, max_amount=2_000_000_000.0),
        LendingFacility("lf_e", "bank_e", CurrencyCode.EUR, rate_bps=1.7, max_amount=80_000_000.0),
    )

    transfer_rules = (
        TransferRule("tr_ab_usd", "acc_a_usd", "acc_b_usd", cost_flat=2_000.0, cost_bps=0.3),
        TransferRule("tr_ba_usd", "acc_b_usd", "acc_a_usd", cost_flat=2_000.0, cost_bps=0.3),
    )

    fx_rates = (
        FXRate(CurrencyCode.USD, CurrencyCode.GBP, rate=0.79, cost_bps=6.0),
        FXRate(CurrencyCode.GBP, CurrencyCode.USD, rate=1.27, cost_bps=6.0),
        FXRate(CurrencyCode.USD, CurrencyCode.INR, rate=83.0, cost_bps=5.0),
        FXRate(CurrencyCode.INR, CurrencyCode.USD, rate=0.012, cost_bps=5.0),
        FXRate(CurrencyCode.USD, CurrencyCode.EUR, rate=0.92, cost_bps=7.0),
        FXRate(CurrencyCode.EUR, CurrencyCode.USD, rate=1.09, cost_bps=7.0),
    )

    cutoff_rules = (
        CutoffRule(CurrencyCode.USD, 1050),  # 17:30
        CutoffRule(CurrencyCode.GBP, 990),  # 16:30
        CutoffRule(CurrencyCode.INR, 960),  # 16:00 -- hard cutoff from the business example
        CutoffRule(CurrencyCode.EUR, 1020),  # 17:00
    )

    scenario = MarketScenario(
        scenario_id=f"demo-{seed}",
        seed=seed,
        start_time=DAY_START,
        end_time=DAY_END,
        currencies=currencies,
        banks=banks,
        accounts=accounts,
        cash_flows=cash_flows,
        obligations=obligations,
        borrowing_facilities=borrowing_facilities,
        lending_facilities=lending_facilities,
        transfer_rules=transfer_rules,
        fx_rates=fx_rates,
        cutoff_rules=cutoff_rules,
    )

    if realism is None or not realism.any_enabled:
        return scenario  # identical to the pre-realism scenario
    return _apply_realism(scenario, realism)


# Illustrative demo values per constraint. Each is applied ONLY when its realism flag is
# on; a disabled constraint leaves the corresponding field at its inert default.
_BORROW_PROCESSING_DELAY_MIN = 15   # constraint 1/3: e.g. draw at 08:30 -> funds 08:45
_FX_SETTLEMENT_DELAY_MIN = 30       # constraint 1/5: convert at 12:45 -> usable 13:15
_BF_B_MAX_INTRADAY_DRAW = 150_000_000.0   # constraint 3: below bf_b's 200M facility max
_BANK_B_EXPOSURE_LIMIT = 180_000_000.0    # constraint 4: aggregate borrow-from + lend-to Bank B
_FX_MAX_NOTIONAL = 100_000_000.0          # constraint 5: per single USD-leg conversion
# constraint 2: obligation_id -> payment-rail release cutoff (earlier than its deadline).
_RAIL_CUTOFFS = {"ob_gbp_1": 840, "ob_inr_1": 945}


def _apply_realism(scenario: MarketScenario, realism: RealismConfig) -> MarketScenario:
    replace = dataclasses.replace
    r = realism

    borrowing_facilities = tuple(
        replace(
            f,
            processing_delay_minutes=_BORROW_PROCESSING_DELAY_MIN if r.enable_processing_delays else f.processing_delay_minutes,
            max_intraday_draw=(
                _BF_B_MAX_INTRADAY_DRAW if (r.enable_borrow_draw_limits and f.facility_id == "bf_b")
                else f.max_intraday_draw
            ),
        )
        for f in scenario.borrowing_facilities
    )

    fx_rates = tuple(
        replace(
            fx,
            settlement_delay_minutes=_FX_SETTLEMENT_DELAY_MIN if r.enable_processing_delays else fx.settlement_delay_minutes,
            max_notional=(
                _FX_MAX_NOTIONAL if (r.enable_fx_notional_limits and fx.currency_from == CurrencyCode.USD)
                else fx.max_notional
            ),
        )
        for fx in scenario.fx_rates
    )

    obligations = scenario.obligations
    if r.enable_payment_rail_cutoffs:
        obligations = tuple(
            replace(ob, rail_cutoff=_RAIL_CUTOFFS.get(ob.obligation_id, ob.rail_cutoff))
            for ob in scenario.obligations
        )

    counterparty_limits = scenario.counterparty_limits
    if r.enable_counterparty_limits:
        counterparty_limits = (CounterpartyLimit("bank_b", _BANK_B_EXPOSURE_LIMIT),)

    return replace(
        scenario,
        borrowing_facilities=borrowing_facilities,
        fx_rates=fx_rates,
        obligations=obligations,
        counterparty_limits=counterparty_limits,
        realism=realism,
    )
