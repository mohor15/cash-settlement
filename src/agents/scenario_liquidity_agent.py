"""Scenario & Liquidity Agent (Phase 2): deterministic, read-only summary of a frozen
MarketScenario, produced BEFORE the GA ever runs.

This agent never touches a Chromosome, never calls run_ga(), and never simulates
anything -- it only reads already-frozen scenario-side dataclasses (BankAccount,
SettlementObligation, CashFlow) and reuses the EXISTING conservative, scenario-level
liquidity projection already relied on by chromosome.py::paired_withdraw_gene
(`_find_future_liquidity_gap`), rather than reimplementing any balance-projection math.
That function is module-private (leading underscore) but deliberately reused here
as-is, unmodified, matching the established pattern elsewhere in this codebase for
reusing sophisticated existing logic instead of duplicating it -- no changes to
chromosome.py were needed or made.

Projected pressure points here are a SCENARIO-ONLY projection: "if no discretionary
action is ever taken, does this account's own opening balance, cash flows, and
obligations alone create a shortfall against its threshold at some future point?" This
is fundamentally different from -- and must never be confused with -- the ACTUAL
post-GA threshold breaches reported by src/analytics/breach_analysis.py, which are
derived from a real simulator run of one specific winning chromosome. A pressure point
here is a property of the RAW SCENARIO, computed before any strategy exists; a breach
there is a property of one CANDIDATE STRATEGY's actual execution, computed after.

Calling convention: `_find_future_liquidity_gap(scenario, account, scenario.start_time,
0.0)` -- the same function `paired_withdraw_gene()` calls with a real (lend_time,
lend_amount) pair -- degrades cleanly to a pure scenario-only projection when given
`lend_time=scenario.start_time` (so every obligation/outflow in the scenario is a
"future" candidate from the very first tick) and `lend_amount=0.0` (so no hypothetical
discretionary draw is ever assumed). This is not a new code path inside that function;
it is the function's own existing logic evaluated at its natural boundary case.

Only the earliest projected gap per account is surfaced, matching
`_find_future_liquidity_gap`'s own designed scope (see its docstring) -- this agent
does not attempt to enumerate every possible future gap on an account, since doing so
would require assuming how an as-yet-nonexistent chromosome resolves the first one,
which is exactly the kind of chromosome-level interpretation a scenario-only pass must
not do.
"""

from typing import Optional

from src.agents.contracts import ScenarioBrief
from src.data.schemas import BankAccount, MarketScenario, SettlementObligation
from src.optimization.chromosome import _find_future_liquidity_gap


def _account_summary(account: BankAccount) -> dict:
    return {
        "account_id": account.account_id,
        "bank_id": account.bank_id,
        "currency": account.currency.value,
        "opening_balance": account.opening_balance,
        "threshold": account.min_threshold,
    }


def _obligation_summary(obligation: SettlementObligation) -> dict:
    return {
        "obligation_id": obligation.obligation_id,
        "account_id": obligation.account_id,
        "currency": obligation.currency.value,
        "amount": obligation.amount,
        "earliest_time": obligation.earliest_time,
        "deadline": obligation.deadline,
        "hard_cutoff": obligation.hard_cutoff,
        "priority": obligation.priority,
        "flexible": obligation.flexible,
        "depends_on": tuple(obligation.depends_on),
    }


def _pressure_point(scenario: MarketScenario, account: BankAccount) -> Optional[dict]:
    need_time, gap = _find_future_liquidity_gap(scenario, account, scenario.start_time, 0.0)
    if need_time is None:
        return None
    return {
        "account_id": account.account_id,
        "currency": account.currency.value,
        "at_time": need_time,
        "projected_shortfall": gap,
    }


def build_scenario_brief(scenario: MarketScenario) -> ScenarioBrief:
    """Pure, read-only pass over `scenario` -- never mutates it (scenario-side
    dataclasses are already frozen, so this is structurally guaranteed as well as
    behaviorally intended), never touches a Chromosome, never calls run_ga(). Returns a
    ScenarioBrief containing only plain, JSON-serializable data -- no live scenario
    reference is retained anywhere in the returned object."""

    accounts_summary = tuple(_account_summary(a) for a in scenario.accounts)
    obligations_summary = tuple(_obligation_summary(o) for o in scenario.obligations)
    projected_pressure_points = tuple(
        point for point in (_pressure_point(scenario, a) for a in scenario.accounts) if point is not None
    )

    return ScenarioBrief(
        scenario_id=scenario.scenario_id,
        accounts_summary=accounts_summary,
        obligations_summary=obligations_summary,
        projected_pressure_points=projected_pressure_points,
    )
