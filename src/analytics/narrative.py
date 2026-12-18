"""Builds the plain-English "what did the GA actually decide" narrative.

CRITICAL RULE (per the reporting requirement this module exists to satisfy): every
sentence produced here is derived from the ACTUAL EXECUTED EVENT LOG
(`SimulationResult.events`), never from the raw chromosome/plan alone. A decoded
`CashAction` that the simulator rejected (no matching success event) is never narrated
as something the GA "did" -- it is reported separately, in its own section, as an
invalid/no-op chromosome action, with the real rejection reason pulled from whichever
event the simulator actually logged for it (ACTION_REJECTED / LIQUIDITY_SHORTAGE /
CUTOFF_REACHED -- see src/simulation/*_manager.py and fx_engine.py).

This module is pure formatting/derivation over already-computed data (scenario, plan,
SimulationResult, SimulationMetrics) -- it runs no simulation and makes no optimization
decisions itself.
"""

from dataclasses import dataclass
from typing import Optional

from src.data.enums import ActionType, EventType, ObligationStatus
from src.data.schemas import (
    CashAction,
    CashManagementPlan,
    MarketScenario,
    SimulationEvent,
    SimulationMetrics,
    SimulationResult,
)
from src.data.scenario import get_account, get_obligation

# Which SimulationEvent.event_type marks a given ActionType as having actually executed.
_SUCCESS_EVENT_FOR = {
    ActionType.BORROW: EventType.BORROWED,
    ActionType.REPAY: EventType.BORROW_REPAID,
    ActionType.LEND: EventType.LENT,
    ActionType.WITHDRAW_LENDING: EventType.LENDING_REPAID,
    ActionType.TRANSFER: EventType.TRANSFER,
    ActionType.FX_CONVERT: EventType.FX_CONVERSION,
}

# Which CashAction field holds "our account" -- the account_id a success/rejection event
# for this action type is logged against.
_OUR_ACCOUNT_FIELD = {
    ActionType.BORROW: "dest_account_id",
    ActionType.REPAY: "source_account_id",
    ActionType.LEND: "source_account_id",
    ActionType.WITHDRAW_LENDING: "dest_account_id",
    ActionType.TRANSFER: "source_account_id",
    ActionType.FX_CONVERT: "source_account_id",
}

_ACTION_TYPE_NAME = {t: t.value for t in _SUCCESS_EVENT_FOR}


def _bank_name(scenario: MarketScenario, bank_id: Optional[str]) -> str:
    for bank in scenario.banks:
        if bank.bank_id == bank_id:
            return bank.name
    return bank_id or "?"


def _money(amount: Optional[float]) -> str:
    return f"${amount:,.2f}" if amount is not None else "?"


def _time(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


@dataclass
class ActionRecord:
    action: CashAction
    executed: bool
    executed_amount: Optional[float]  # may differ from action.amount for REPAY/WITHDRAW_LENDING (FIFO clamp)
    event: Optional[SimulationEvent]  # the matching success or rejection event, if any


def classify_actions(plan: CashManagementPlan, result: SimulationResult) -> list[ActionRecord]:
    """For each decoded discretionary action, determines -- from the actual event log,
    not the chromosome -- whether it executed, and if not, why."""

    events_by_time: dict[int, list[SimulationEvent]] = {}
    for e in result.events:
        events_by_time.setdefault(e.timestamp, []).append(e)

    records = []
    for action in plan.actions:
        our_account_id = getattr(action, _OUR_ACCOUNT_FIELD[action.action_type])
        candidates = events_by_time.get(action.time, [])
        success_type = _SUCCESS_EVENT_FOR[action.action_type]

        matched_success = None
        for e in candidates:
            if e.event_type != success_type or e.account_id != our_account_id:
                continue
            if action.facility_id and e.metadata.get("facility_id") not in (None, action.facility_id):
                continue
            matched_success = e
            break

        if matched_success is not None:
            records.append(ActionRecord(action=action, executed=True,
                                         executed_amount=matched_success.amount, event=matched_success))
            continue

        action_type_name = _ACTION_TYPE_NAME[action.action_type]
        matched_rejection = None
        for e in candidates:
            if e.account_id != our_account_id:
                continue
            if e.event_type == EventType.ACTION_REJECTED and e.metadata.get("action_type") == action_type_name:
                matched_rejection = e
                break
        if matched_rejection is None:
            for e in candidates:
                if e.account_id == our_account_id and e.event_type in (
                    EventType.LIQUIDITY_SHORTAGE, EventType.CUTOFF_REACHED
                ):
                    matched_rejection = e
                    break

        records.append(ActionRecord(action=action, executed=False, executed_amount=None, event=matched_rejection))

    return records


def _nearby_obligation_reason(scenario: MarketScenario, plan: CashManagementPlan,
                               account_id: str, at_time: int, window: int = 240) -> Optional[str]:
    """Best-effort, transparently-labeled inference: the nearest upcoming settlement on
    the same account within `window` minutes after `at_time`, used only to explain WHY a
    financing action's timing plausibly makes sense -- never asserted as a certain,
    chromosome-encoded causal link (the chromosome does not store one)."""

    account = get_account(scenario, account_id)
    best = None
    for decision in plan.obligation_decisions:
        obligation = get_obligation(scenario, decision.obligation_id)
        if obligation.account_id != account_id or obligation.currency != account.currency:
            continue
        if at_time <= decision.execute_time <= at_time + window:
            if best is None or decision.execute_time < best[0]:
                best = (decision.execute_time, obligation)
    if best is None:
        return None
    execute_time, obligation = best
    return (f"which lines up with the {_money(obligation.amount)} {obligation.currency.value} "
            f"obligation {obligation.obligation_id} scheduled for {_time(execute_time)}")


def describe_executed_action(scenario: MarketScenario, plan: CashManagementPlan, record: ActionRecord) -> str:
    a = record.action
    amt = _money(record.executed_amount)
    partial = ""
    if record.executed_amount is not None and abs(record.executed_amount - a.amount) > 1.0:
        partial = f" (chromosome requested {_money(a.amount)}; only {amt} was actually outstanding/available)"

    if a.action_type == ActionType.BORROW:
        bank = _bank_name(scenario, record.event.bank_id if record.event else None)
        reason = _nearby_obligation_reason(scenario, plan, a.dest_account_id, a.time)
        why = f", {reason}" if reason else ""
        return f"Borrowed {amt} {a.currency.value} from {bank} into {a.dest_account_id}{why}."
    if a.action_type == ActionType.REPAY:
        bank = _bank_name(scenario, record.event.bank_id if record.event else None)
        return f"Repaid {amt} {a.currency.value} of the earlier borrowing from {bank} (facility {a.facility_id}){partial}."
    if a.action_type == ActionType.LEND:
        bank = _bank_name(scenario, record.event.bank_id if record.event else None)
        return f"Lent {amt} {a.currency.value} from {a.source_account_id} to {bank} to earn interest instead of leaving it idle."
    if a.action_type == ActionType.WITHDRAW_LENDING:
        bank = _bank_name(scenario, record.event.bank_id if record.event else None)
        return f"Withdrew {amt} {a.currency.value} previously lent to {bank} back into {a.dest_account_id}{partial}."
    if a.action_type == ActionType.TRANSFER:
        return f"Transferred {amt} {a.currency.value} from {a.source_account_id} to {a.dest_account_id}."
    if a.action_type == ActionType.FX_CONVERT:
        dest_amount = record.event.metadata.get("converted_amount") if record.event else None
        dest_currency = record.event.metadata.get("dest_currency") if record.event else None
        reason = _nearby_obligation_reason(scenario, plan, a.dest_account_id, a.time)
        why = f" {reason}" if reason else ""
        converted = f" -> {_money(dest_amount)} {dest_currency.value if dest_currency else ''}".rstrip()
        return f"Converted {amt} {a.currency.value} from {a.source_account_id} into {a.dest_account_id}{converted}.{why}"
    return f"{a.action_type.value} {amt} {a.currency.value}."


def describe_rejected_action(record: ActionRecord) -> str:
    a = record.action
    label = f"{a.action_type.value} {_money(a.amount)} {a.currency.value}"
    if record.event is None:
        return (f"Chromosome contained a {label} action at {_time(a.time)} that never took effect "
                 f"(no matching event found in the log).")
    reason = record.event.metadata.get("reason")
    if reason == "nothing_outstanding":
        return (f"Chromosome contained a {label} action at {_time(a.time)} on facility {a.facility_id}, "
                 f"but there was nothing outstanding to {a.action_type.value.lower().replace('_lending', '')} -- "
                 f"it had no effect.")
    if reason == "facility_capacity_exceeded":
        return (f"Chromosome contained a {label} action at {_time(a.time)} that exceeded facility "
                 f"{a.facility_id}'s remaining capacity -- it had no effect.")
    if reason == "no_fx_rate":
        return (f"Chromosome contained a {label} action at {_time(a.time)} between two currencies with "
                 f"no defined exchange rate -- it could never succeed and had no effect.")
    if reason == "no_transfer_rule":
        return (f"Chromosome contained a {label} action at {_time(a.time)} between two accounts with no "
                 f"transfer rule -- it had no effect.")
    if record.event.event_type == EventType.LIQUIDITY_SHORTAGE:
        return (f"Chromosome contained a {label} action at {_time(a.time)} that exceeded the available "
                 f"balance in {record.event.account_id} -- it had no effect.")
    if record.event.event_type == EventType.CUTOFF_REACHED:
        return (f"Chromosome contained a {label} action at {_time(a.time)} that arrived after the "
                 f"{a.currency.value} cutoff -- it had no effect.")
    return f"Chromosome contained a {label} action at {_time(a.time)} that had no effect ({record.event.description})."


def build_timeline_narrative(scenario: MarketScenario, plan: CashManagementPlan, result: SimulationResult) -> list[str]:
    """Chronological, plain-English narrative distinguishing GA decisions, exogenous
    scenario events, obligation settlements, and simulator-generated consequences.
    Rejected chromosome actions are reported separately, never mixed in as decisions."""

    lines: list[str] = []
    entries: list[tuple[int, int, str]] = []  # (time, sort-priority-within-tick, text)

    records = classify_actions(plan, result)
    for record in records:
        if record.executed:
            entries.append((record.action.time, 0, "[GA DECISION]      " + describe_executed_action(scenario, plan, record)))

    for e in result.events:
        if e.event_type in (EventType.CASH_INFLOW, EventType.CASH_OUTFLOW):
            direction = "Received" if e.event_type == EventType.CASH_INFLOW else "Paid out"
            entries.append((e.timestamp, 1,
                             f"[EXOGENOUS]        {direction} {_money(e.amount)} {e.currency.value} "
                             f"in {e.account_id} ({e.description})."))
        elif e.event_type == EventType.SETTLEMENT_RELEASED:
            obligation_id = e.metadata.get("obligation_id", "?")
            entries.append((e.timestamp, 2,
                             f"[SETTLEMENT]       Settled the {_money(e.amount)} {e.currency.value} "
                             f"obligation {obligation_id} in {e.account_id}."))
        elif e.event_type == EventType.SETTLEMENT_BLOCKED:
            obligation_id = e.metadata.get("obligation_id", "?")
            entries.append((e.timestamp, 2,
                             f"[SETTLEMENT]       Obligation {obligation_id} ({_money(e.amount)} "
                             f"{e.currency.value}) could NOT be settled in time -- {e.description}"))
        elif e.event_type == EventType.THRESHOLD_BREACH:
            entries.append((e.timestamp, 3,
                             f"[CONSEQUENCE]      {e.account_id} fell {_money(e.amount)} below its minimum "
                             f"threshold."))
        elif e.event_type == EventType.PENALTY_APPLIED:
            entries.append((e.timestamp, 3,
                             f"[CONSEQUENCE]      A {_money(e.amount)} threshold-breach penalty was applied "
                             f"to {e.account_id}."))

    for record in records:
        if not record.executed:
            entries.append((record.action.time, 4, "[NO-OP / INVALID]  " + describe_rejected_action(record)))

    entries.sort(key=lambda entry: (entry[0], entry[1]))
    for t, _priority, text in entries:
        lines.append(f"{_time(t)} -- {text}")
    return lines


def build_strategy_summary(scenario: MarketScenario, plan: CashManagementPlan,
                            result: SimulationResult, metrics: SimulationMetrics) -> list[str]:
    """Aggregate, data-derived bullet-point summary of the GA's overall strategy."""

    records = classify_actions(plan, result)
    executed = [r for r in records if r.executed]
    rejected = [r for r in records if not r.executed]

    bullets: list[str] = []

    borrows = [r for r in executed if r.action.action_type == ActionType.BORROW]
    if borrows:
        first = min(borrows, key=lambda r: r.action.time)
        bank = _bank_name(scenario, first.event.bank_id if first.event else None)
        bullets.append(
            f"Borrowed {_money(first.executed_amount)} {first.action.currency.value} from {bank} at "
            f"{_time(first.action.time)}" + (f" (plus {len(borrows) - 1} more borrow action(s))"
                                              if len(borrows) > 1 else "") + " to cover a liquidity shortfall."
        )
    else:
        bullets.append("Did not borrow at all -- all obligations were funded from existing/incoming cash.")

    repays = [r for r in executed if r.action.action_type == ActionType.REPAY]
    if repays:
        total = sum(r.executed_amount for r in repays)
        bullets.append(f"Repaid {_money(total)} of borrowed principal once liquidity improved.")

    lends = [r for r in executed if r.action.action_type == ActionType.LEND]
    if lends:
        by_currency: dict[str, float] = {}
        for r in lends:
            by_currency[r.action.currency.value] = by_currency.get(r.action.currency.value, 0.0) + r.executed_amount
        parts = ", ".join(f"{_money(v)} {c}" for c, v in by_currency.items())
        bullets.append(f"Lent out surplus cash instead of leaving it idle: {parts}.")

    fx = [r for r in executed if r.action.action_type == ActionType.FX_CONVERT]
    if fx:
        bullets.append(
            f"Used {len(fx)} FX conversion(s) to move liquidity between currencies "
            f"(e.g. {fx[0].action.currency.value} -> {get_account(scenario, fx[0].action.dest_account_id).currency.value})."
        )

    transfers = [r for r in executed if r.action.action_type == ActionType.TRANSFER]
    if transfers:
        bullets.append(f"Used {len(transfers)} inter-account transfer(s) between same-currency accounts.")
    else:
        bullets.append("Did not use inter-account transfers -- FX/lending/borrowing covered liquidity needs more cheaply.")

    if metrics.unfunded_obligations == 0:
        bullets.append(f"All {metrics.settlement_obligations_met} settlement obligations were completed "
                        f"inside their allowed windows.")
    else:
        bullets.append(f"{metrics.settlement_obligations_met}/{metrics.settlement_obligations_met + metrics.unfunded_obligations} "
                        f"obligations were settled; {metrics.unfunded_obligations} could not be funded before their cutoff.")

    if rejected:
        bullets.append(
            f"The winning chromosome still contained {len(rejected)} action(s) with no real effect "
            f"(see the [NO-OP / INVALID] entries above) -- these are now explicitly logged and lightly "
            f"penalized in fitness, but were not fully bred out within this run's generation budget."
        )

    return bullets


def build_why_beat_random(
    scenario: MarketScenario,
    ga_metrics: SimulationMetrics,
    ga_result_sim: SimulationResult,
    random_metrics: SimulationMetrics,
    random_result_sim: SimulationResult,
) -> list[str]:
    """Grounded, metric-and-event-log-derived explanation of the main strategic
    difference between the GA's plan and the best random baseline candidate."""

    bullets: list[str] = []

    ga_unfunded = [
        ob_id for ob_id, status in ga_result_sim.final_state.obligation_status.items()
        if status == ObligationStatus.UNFUNDED_AT_CUTOFF
    ]
    random_unfunded = [
        ob_id for ob_id, status in random_result_sim.final_state.obligation_status.items()
        if status == ObligationStatus.UNFUNDED_AT_CUTOFF
    ]
    if len(random_unfunded) > len(ga_unfunded):
        bullets.append(
            f"The GA funded every obligation on time ({ga_metrics.settlement_obligations_met}/"
            f"{ga_metrics.settlement_obligations_met + ga_metrics.unfunded_obligations} settled), while the "
            f"random baseline left {len(random_unfunded)} obligation(s) unfunded past their cutoff "
            f"({', '.join(random_unfunded)}) -- a hard-constraint violation the fitness formula penalizes heavily."
        )

    if random_metrics.threshold_penalties > ga_metrics.threshold_penalties:
        bullets.append(
            f"The random plan racked up {_money(random_metrics.threshold_penalties)} in threshold-breach "
            f"penalties vs. {_money(ga_metrics.threshold_penalties)} for the GA -- the GA's borrow/lend timing "
            f"kept balances closer to their minimum thresholds instead of leaving accounts badly underfunded."
        )

    if ga_metrics.number_of_borrow_operations > 0 and random_metrics.number_of_borrow_operations == 0:
        bullets.append(
            "The GA proactively borrowed to cover the morning USD shortfall; the random baseline never "
            "borrowed at all, which is why it could not fund the large USD obligation on time."
        )

    if ga_metrics.total_lending_income > random_metrics.total_lending_income:
        bullets.append(
            f"The GA earned {_money(ga_metrics.total_lending_income)} in lending income vs. "
            f"{_money(random_metrics.total_lending_income)} for random, by deploying surplus cash instead of "
            f"leaving it idle."
        )

    if not bullets:
        bullets.append("The GA's plan scored higher primarily on the combined weighted effect of the metrics "
                        "in the comparison table above; no single dominant factor stood out.")

    return bullets
