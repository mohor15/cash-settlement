"""Tier-2 read-only diagnostics: does the specific cumulative multi-action drain
mechanism identified for seed 42 -- 2+ LEND/FX_CONVERT actions draining one account
before a later obligation on that account, each individually showing gap=0 when
evaluated in isolation -- still exist once the GA has had substantially more search
budget (80 generations instead of 40)?

This module REUSES (imports, never reimplements) the exact scenario-level liquidity-gap
projection already used by src/optimization/chromosome.py::paired_withdraw_gene
(`_find_future_liquidity_gap`), so the "individual LEND gap" reported here is defined
identically to what the GA's own liquidity-aware mutation operator computes for that same
LEND in isolation. No optimizer/simulator/fitness/generation/repair code is imported for
its side effects or modified -- these are read-only calls against already-decoded plans.
"""

from dataclasses import asdict, dataclass
from typing import Optional

from src.analytics.breach_analysis import ThresholdBreachSummary, draining_actions_for_account
from src.data.enums import ActionType
from src.data.schemas import CashManagementPlan, MarketScenario
from src.data.scenario import get_account
from src.optimization.chromosome import _find_future_liquidity_gap

_DRAIN_TYPES = (ActionType.LEND, ActionType.FX_CONVERT)


@dataclass
class LendGapCheck:
    time: int
    amount: float
    need_time: Optional[int]
    gap: float


@dataclass
class MechanismCheck:
    account_id: str
    drain_action_count: int
    has_later_obligation_on_account: bool
    mechanism_detected: bool  # exactly: drain_action_count >= 2 AND has_later_obligation_on_account
    lend_gap_checks: list  # list of dicts (asdict(LendGapCheck)) -- only LEND actions among the drainers


def _account_has_later_obligation(scenario: MarketScenario, account_id: str, after_time: int) -> bool:
    return any(ob.account_id == account_id and ob.hard_cutoff > after_time for ob in scenario.obligations)


def classify_cumulative_drain_mechanism(
    breach: ThresholdBreachSummary, plan: CashManagementPlan, scenario: MarketScenario
) -> MechanismCheck:
    draining = draining_actions_for_account(plan, breach.account_id)
    drain_actions = [a for a in draining if a.action_type in _DRAIN_TYPES]
    last_drain_time = max((a.time for a in drain_actions), default=-1)
    has_later_ob = _account_has_later_obligation(scenario, breach.account_id, last_drain_time)

    account = get_account(scenario, breach.account_id)
    lend_checks = []
    for a in drain_actions:
        if a.action_type != ActionType.LEND:
            continue
        need_time, gap = _find_future_liquidity_gap(scenario, account, a.time, a.amount)
        lend_checks.append(asdict(LendGapCheck(time=a.time, amount=a.amount, need_time=need_time, gap=gap)))

    return MechanismCheck(
        account_id=breach.account_id,
        drain_action_count=len(drain_actions),
        has_later_obligation_on_account=has_later_ob,
        mechanism_detected=len(drain_actions) >= 2 and has_later_ob,
        lend_gap_checks=lend_checks,
    )
