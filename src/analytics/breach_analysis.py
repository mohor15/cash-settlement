"""Structured, read-only extraction of per-account threshold-breach summaries and final
balances from an already-computed SimulationResult.

Breach detection here is pure aggregation over the exact same EventType.THRESHOLD_BREACH
events that src/simulation/bank_manager.py::check_threshold already logs and that
src/simulation/metrics.py already sums (via the sibling PENALTY_APPLIED event) into
SimulationMetrics.threshold_penalties. No threshold/penalty logic is reimplemented here.

`draining_actions_for_account` is a plain filter over an already-decoded
CashManagementPlan's actions -- it surfaces which discretionary actions drew on a
breached account so a human can manually judge whether a breach looks like the
cumulative-drain pattern (multiple actions each individually small enough to look safe).
It performs no liquidity/cumulative-balance interpretation itself.
"""

from dataclasses import dataclass

from src.data.enums import CurrencyCode, EventType
from src.data.schemas import CashAction, CashManagementPlan, MarketScenario, SimulationResult


@dataclass
class ThresholdBreachSummary:
    account_id: str
    currency: CurrencyCode
    total_shortfall: float
    breach_tick_count: int
    first_breach_time: int
    last_breach_time: int
    # Sum of this account's own PENALTY_APPLIED event amounts -- the same events
    # src/simulation/metrics.py already sums (across ALL accounts) into
    # SimulationMetrics.threshold_penalties. This is the account-level breakdown of
    # that same authoritative total, not a new calculation -- penalty is proportional
    # to each tick's own shortfall (see src/rules/liquidity_rules.py::compute_threshold_penalty),
    # so it is NOT total_shortfall * some fixed rate derivable from this summary alone,
    # and it must never be divided by breach_tick_count to infer a per-tick figure --
    # individual ticks can have different shortfalls and therefore different penalties.
    # Defaults to 0.0 so existing callers that construct this dataclass without it
    # (e.g. tests/test_tier2_diagnostics.py) remain valid.
    total_penalty: float = 0.0


def compute_threshold_breaches(sim_result: SimulationResult) -> list[ThresholdBreachSummary]:
    by_account: dict[str, list] = {}
    penalty_by_account: dict[str, float] = {}
    for e in sim_result.events:
        if e.event_type == EventType.THRESHOLD_BREACH:
            by_account.setdefault(e.account_id, []).append(e)
        elif e.event_type == EventType.PENALTY_APPLIED:
            penalty_by_account[e.account_id] = penalty_by_account.get(e.account_id, 0.0) + e.amount

    summaries = []
    for account_id, events in by_account.items():
        events_sorted = sorted(events, key=lambda e: e.timestamp)
        summaries.append(
            ThresholdBreachSummary(
                account_id=account_id,
                currency=events_sorted[0].currency,
                total_shortfall=sum(e.amount for e in events_sorted),
                breach_tick_count=len(events_sorted),
                first_breach_time=events_sorted[0].timestamp,
                last_breach_time=events_sorted[-1].timestamp,
                total_penalty=penalty_by_account.get(account_id, 0.0),
            )
        )
    return sorted(summaries, key=lambda s: s.account_id)


def compute_final_balances(sim_result: SimulationResult, scenario: MarketScenario) -> dict[str, float]:
    return {account.account_id: sim_result.final_state.balances[account.account_id] for account in scenario.accounts}


def draining_actions_for_account(plan: CashManagementPlan, account_id: str) -> list[CashAction]:
    return sorted((a for a in plan.actions if a.source_account_id == account_id), key=lambda a: a.time)
