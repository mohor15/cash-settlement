"""The intraday simulator: the single place that turns (frozen scenario, candidate plan)
into a SimulationResult. Contains NO GA logic and NO fitness/scoring logic -- it only
executes cash mechanics and records what happened. See src/optimization/fitness.py for
how SimulationMetrics (derived in metrics.py) are turned into a fitness score.

Determinism: given the same scenario and plan, `run_simulation` always produces the same
result -- there is no randomness inside the simulator itself.

Settlement timing is driven exclusively by `plan.obligation_decisions` (one per
obligation). `plan.actions` covers the discretionary BORROW/REPAY/LEND/WITHDRAW_LENDING/
TRANSFER/FX_CONVERT operations; a SETTLE or HOLD entry in `plan.actions` is a defensive
no-op (chromosome decoding never emits one -- see optimization/chromosome.py).
"""

from src.data.enums import ActionType, EventType
from src.data.schemas import CashManagementPlan, MarketScenario, SimulationResult
from src.data.scenario import get_obligation
from src.simulation.bank_manager import check_threshold
from src.simulation.borrowing_manager import process_borrow, process_repay
from src.simulation.clock import build_event_timeline
from src.simulation.events import log_cash_flow, snapshot_balances
from src.simulation.fx_engine import process_fx_convert
from src.simulation.ledger import Ledger
from src.simulation.lending_manager import process_lend, process_withdraw_lending
from src.simulation.settlement_manager import try_settle
from src.simulation.state import build_initial_state
from src.simulation.transfer_manager import process_transfer

# Canonical within-tick ordering (deterministic). Each tick `t` applies, in this order:
#   0. matured deferred credits  -- BORROW draw-downs / FX settlements whose
#      available_time <= t become spendable NOW, before anything else at this tick
#      (constraints 1/3/5). This list is always empty unless
#      realism.enable_processing_delays produced a PendingCredit, so for the existing
#      demo scenario step 0 is a no-op and ticks 1-5 below are byte-identical to before.
#   1. exogenous cash flows
#   2. discretionary plan actions, sub-ordered by _ACTION_ORDER
#   3. obligation settlement attempts
#   4. per-account threshold checks
#   5. balance snapshot
#
# Actions at the same timestamp are applied in this order so that funds freed up by a
# repay/withdrawal are available to fund a transfer/FX/new-borrow at the same tick, and
# new borrowing/lending is settled before it is possibly lent back out again.
_ACTION_ORDER = {
    ActionType.REPAY: 0,
    ActionType.WITHDRAW_LENDING: 1,
    ActionType.TRANSFER: 2,
    ActionType.FX_CONVERT: 3,
    ActionType.BORROW: 4,
    ActionType.LEND: 5,
    ActionType.SETTLE: 6,
    ActionType.HOLD: 7,
}


def run_simulation(scenario: MarketScenario, plan: CashManagementPlan) -> SimulationResult:
    state = build_initial_state(scenario)
    ledger = Ledger()

    timeline = build_event_timeline(scenario, plan)
    cash_flows_by_time: dict[int, list] = {}
    for cf in scenario.cash_flows:
        cash_flows_by_time.setdefault(cf.time, []).append(cf)

    actions_by_time: dict[int, list] = {}
    for action in plan.actions:
        actions_by_time.setdefault(action.time, []).append(action)

    execute_time_by_obligation = {d.obligation_id: d.execute_time for d in plan.obligation_decisions}

    balance_timeline: list[tuple[int, dict]] = []

    for t in timeline:
        state.time = t

        _apply_matured_credits(state, ledger, t)

        for cf in cash_flows_by_time.get(t, []):
            state.balances[cf.account_id] += cf.amount
            log_cash_flow(ledger, cf)

        for action in sorted(actions_by_time.get(t, []), key=lambda a: _ACTION_ORDER[a.action_type]):
            _apply_action(scenario, state, ledger, action)

        for obligation in scenario.obligations:
            due_time = execute_time_by_obligation.get(obligation.obligation_id, obligation.earliest_time)
            if t >= due_time:
                try_settle(scenario, state, ledger, t, obligation)

        for account in scenario.accounts:
            check_threshold(scenario, state, account.account_id, t, ledger)

        balance_timeline.append((t, snapshot_balances(state.balances)))

    # Final sweep: drain any deferred credits that had not matured by the last timeline
    # tick (so end-of-day balances are correct), then attempt anything still pending
    # (should already be resolved since hard_cutoff/deadline are in the timeline, but
    # this guards edge cases such as an obligation whose earliest_time is after
    # scenario.end_time). Both are no-ops for the existing demo scenario.
    _apply_matured_credits(state, ledger, scenario.end_time, drain_all=True)
    for obligation in scenario.obligations:
        try_settle(scenario, state, ledger, scenario.end_time, obligation)

    return SimulationResult(events=ledger.events, final_state=state, balance_timeline=balance_timeline)


def _apply_matured_credits(state, ledger: Ledger, t: int, drain_all: bool = False) -> None:
    """Step 0 of the within-tick order: credit every PendingCredit whose available_time
    has been reached (or all of them, in the end-of-day sweep). Deterministic order:
    (available_time, seq). No-op when state.pending_credits is empty -- which is always
    the case unless realism.enable_processing_delays created one."""

    if not state.pending_credits:
        return
    due = [pc for pc in state.pending_credits if drain_all or pc.available_time <= t]
    if not due:
        return
    remaining = [pc for pc in state.pending_credits if not (drain_all or pc.available_time <= t)]
    state.pending_credits = remaining
    for pc in sorted(due, key=lambda c: (c.available_time, c.seq)):
        state.balances[pc.account_id] += pc.amount
        meta = dict(pc.metadata)
        currency = meta.pop("currency", None)
        ledger.log(
            t, EventType.FUNDS_AVAILABLE, account_id=pc.account_id,
            currency=currency, amount=pc.amount,
            description=f"{pc.kind} of {pc.amount:,.2f} released (initiated at t={pc.origin_time})",
            kind=pc.kind, origin_time=pc.origin_time, **meta,
        )


def _apply_action(scenario: MarketScenario, state, ledger: Ledger, action) -> None:
    t = action.time
    if action.action_type == ActionType.BORROW:
        process_borrow(scenario, state, ledger, t, action.facility_id, action.dest_account_id, action.amount)
    elif action.action_type == ActionType.REPAY:
        process_repay(scenario, state, ledger, t, action.facility_id, action.source_account_id, action.amount)
    elif action.action_type == ActionType.LEND:
        process_lend(scenario, state, ledger, t, action.facility_id, action.source_account_id, action.amount)
    elif action.action_type == ActionType.WITHDRAW_LENDING:
        process_withdraw_lending(
            scenario, state, ledger, t, action.facility_id, action.dest_account_id, action.amount
        )
    elif action.action_type == ActionType.TRANSFER:
        process_transfer(
            scenario, state, ledger, t, action.source_account_id, action.dest_account_id, action.amount
        )
    elif action.action_type == ActionType.FX_CONVERT:
        process_fx_convert(
            scenario, state, ledger, t, action.source_account_id, action.dest_account_id, action.amount
        )
    # SETTLE / HOLD: no-op, see module docstring.
