"""Compact, chronological, STRUCTURED summary of one winning strategy's actual behaviour.

This is pure aggregation/formatting over already-computed authoritative structures:

  * the decoded ``CashManagementPlan`` -- ``plan.actions`` / ``plan.obligation_decisions``
    -- i.e. the exact discretionary sequence the genetic algorithm chose; and
  * the ``SimulationResult`` that ``src/agents/validation_risk_agent.py`` already
    produced by independently re-simulating that plan -- ``sim_result.events``
    (the authoritative simulator event log) and ``sim_result.balance_timeline``
    (end-of-tick balance snapshots).

No simulation is run here and no business rule (interest, penalty, FX rate, cutoff) is
recomputed: every number in a row is copied straight from an authoritative
``SimulationEvent``, ``CashAction`` or scenario field. The action -> event matching
reuses ``src/analytics/narrative.py::classify_actions`` (which decides, from the event
log, whether each decoded action actually executed).

Rows are returned already sorted chronologically. Each row is a plain dict with a fixed
key set so downstream renderers (the pipeline story; the Explanation Agent's compact
Qwen context) can project whatever subset they need.
"""

import bisect

from src.analytics.narrative import classify_actions
from src.data.enums import ActionType, EventType

# ActionType -> the compact label used in a timeline row.
_GA_ACTION_LABEL = {
    ActionType.BORROW: "BORROW",
    ActionType.REPAY: "REPAY",
    ActionType.LEND: "LEND",
    ActionType.WITHDRAW_LENDING: "WITHDRAW_LENDING",
    ActionType.TRANSFER: "TRANSFER",
    ActionType.FX_CONVERT: "FX_CONVERT",
}

_BANK_COUNTERPARTY_ACTIONS = (
    ActionType.BORROW, ActionType.REPAY, ActionType.LEND, ActionType.WITHDRAW_LENDING,
)

# Sort priority WITHIN one minute (mirrors src/analytics/narrative.build_timeline_narrative):
# the GA's decision comes first, then exogenous cash, then the settlement it enabled,
# then the simulator's consequence (breach / penalty).
_SOURCE_PRIORITY = {"GA_DECISION": 0, "EXOGENOUS": 1, "OBLIGATION": 2, "SIMULATOR": 3}

# Every row carries exactly these keys (missing values are None) so renderers are simple.
_ROW_KEYS = (
    "time", "time_hhmm", "source", "event", "account_id", "counterparty", "currency",
    "amount", "executed", "result", "reason",
    "rate_bps", "cost", "income", "fx_to_currency", "fx_converted_amount",
    "obligation_id", "deadline", "deadline_hhmm", "on_time",
    "min_threshold", "balance_before", "balance_after", "above_threshold_after",
    "shortfall", "penalty",
)


def _hhmm(minutes) -> str:
    try:
        m = int(round(float(minutes)))
    except (TypeError, ValueError):
        return str(minutes)
    return f"{m // 60:02d}:{m % 60:02d}"


def _bank_name(scenario, bank_id):
    if bank_id is None:
        return None
    for b in scenario.banks:
        if b.bank_id == bank_id:
            return b.name
    return bank_id


def _obligation(scenario, obligation_id):
    for o in scenario.obligations:
        if o.obligation_id == obligation_id:
            return o
    return None


def _balances_around(balance_timeline, account_id, minute, opening):
    """(before, after) balance for ``account_id`` around ``minute``, read straight from
    the authoritative end-of-tick snapshots. ``before`` falls back to ``opening`` when
    the event is at/at-before the first snapshot; either may be None if the account is
    absent from the snapshots."""

    if account_id is None or not balance_timeline:
        return None, None
    times = [entry[0] for entry in balance_timeline]
    idx = bisect.bisect_left(times, minute)
    before = balance_timeline[idx - 1][1].get(account_id) if idx > 0 else opening
    after = None
    if idx < len(balance_timeline):
        after = balance_timeline[idx][1].get(account_id)
    return before, after


def _blank_row() -> dict:
    return {k: None for k in _ROW_KEYS}


def build_strategy_timeline(scenario, plan, sim_result) -> tuple:
    """Chronological structured rows for the winning strategy. See module docstring."""

    thresholds = {a.account_id: a.min_threshold for a in scenario.accounts}
    opening = {a.account_id: a.opening_balance for a in scenario.accounts}
    bt = sim_result.balance_timeline
    rows: list = []

    # ---- GA decisions (executed and rejected), matched to their simulator events ----
    for rec in classify_actions(plan, sim_result):
        a = rec.action
        ev = rec.event
        acct = a.source_account_id or a.dest_account_id
        if a.action_type in _BANK_COUNTERPARTY_ACTIONS:
            counterparty = _bank_name(scenario, ev.bank_id if ev is not None else a.dest_bank_id or a.source_bank_id)
        elif a.action_type in (ActionType.TRANSFER, ActionType.FX_CONVERT):
            counterparty = a.dest_account_id
        else:
            counterparty = None

        before, after = _balances_around(bt, acct, a.time, opening.get(acct))
        row = _blank_row()
        row.update(
            time=a.time, time_hhmm=_hhmm(a.time), source="GA_DECISION",
            event=_GA_ACTION_LABEL.get(a.action_type, a.action_type.value),
            account_id=acct, counterparty=counterparty,
            currency=a.currency.value if a.currency else None,
            amount=(rec.executed_amount if rec.executed else a.amount),
            executed=bool(rec.executed),
            min_threshold=thresholds.get(acct),
            balance_before=before, balance_after=after,
            above_threshold_after=(after >= thresholds[acct]) if (after is not None and acct in thresholds) else None,
            reason="not recorded",
        )
        md = (ev.metadata if ev is not None else None) or {}
        if rec.executed:
            row["result"] = "executed"
            if a.action_type == ActionType.BORROW:
                row["rate_bps"], row["cost"] = md.get("rate_bps"), md.get("cost")
            elif a.action_type == ActionType.LEND:
                row["rate_bps"], row["income"] = md.get("rate_bps"), md.get("income")
            elif a.action_type == ActionType.FX_CONVERT:
                row["cost"] = md.get("cost")
                dest_ccy = md.get("dest_currency")
                row["fx_to_currency"] = dest_ccy.value if hasattr(dest_ccy, "value") else dest_ccy
                row["fx_converted_amount"] = md.get("converted_amount")
            elif a.action_type == ActionType.TRANSFER:
                row["cost"] = md.get("cost")
        else:
            row["result"] = "rejected (no economic effect)"
            if ev is not None:
                row["reason"] = md.get("reason") or ev.event_type.value
        rows.append(row)

    # ---- simulator / exogenous / obligation events (not tied to a discretionary action) ----
    for ev in sim_result.events:
        et = ev.event_type
        base = _blank_row()
        base.update(
            time=ev.timestamp, time_hhmm=_hhmm(ev.timestamp), account_id=ev.account_id,
            currency=ev.currency.value if ev.currency else None, amount=ev.amount,
            reason="not recorded",
        )
        if et == EventType.SETTLEMENT_RELEASED:
            ob = _obligation(scenario, ev.metadata.get("obligation_id"))
            on_time = (ev.timestamp <= ob.deadline) if ob is not None else None
            base.update(
                source="OBLIGATION", event="OBLIGATION_SETTLED",
                obligation_id=ev.metadata.get("obligation_id"),
                deadline=(ob.deadline if ob is not None else None),
                deadline_hhmm=(_hhmm(ob.deadline) if ob is not None else None),
                on_time=on_time,
                result=("settled on time" if on_time else "settled late") if on_time is not None else "settled",
            )
            rows.append(base)
        elif et == EventType.SETTLEMENT_BLOCKED:
            base.update(
                source="OBLIGATION", event="OBLIGATION_BLOCKED",
                obligation_id=ev.metadata.get("obligation_id"),
                result="blocked - not settled", reason=ev.description or "not recorded",
            )
            rows.append(base)
        elif et in (EventType.CASH_INFLOW, EventType.CASH_OUTFLOW):
            inflow = et == EventType.CASH_INFLOW
            base.update(
                source="EXOGENOUS", event="CASH_INFLOW" if inflow else "CASH_OUTFLOW",
                result="scheduled cash arrived" if inflow else "scheduled cash paid out",
            )
            rows.append(base)
        elif et == EventType.THRESHOLD_BREACH:
            before, after = _balances_around(bt, ev.account_id, ev.timestamp, opening.get(ev.account_id))
            base.update(
                source="SIMULATOR", event="THRESHOLD_BREACH", shortfall=ev.amount,
                min_threshold=thresholds.get(ev.account_id),
                balance_before=before, balance_after=after, above_threshold_after=False,
                result="fell below minimum threshold (soft breach)",
            )
            rows.append(base)
        elif et == EventType.PENALTY_APPLIED:
            base.update(
                source="SIMULATOR", event="PENALTY_APPLIED", penalty=ev.amount,
                result="soft threshold-breach penalty charged",
            )
            rows.append(base)

    rows.sort(key=lambda r: (r["time"], _SOURCE_PRIORITY.get(r["source"], 9)))
    return tuple(rows)


def compact_timeline_rows(timeline) -> tuple:
    """Ordered, DIGIT-FREE projection of ``build_strategy_timeline`` output for the
    Explanation Agent's Qwen context.

    Clock times, amounts, balances and rates are deliberately dropped -- they live in the
    deterministic pipeline story, and letting qwen3:8b echo them as prose digits would
    trip the (unchanged) coverage gate in verify_claims. Consecutive identical rows (e.g.
    the same account breaching its threshold tick after tick) are collapsed to one, so a
    sustained condition reads as one step rather than a wall of repeats. Qwen narrates
    ORDER and CAUSALITY qualitatively from these rows and still cites the FACT TABLE for
    every number. Remaining rows stay in chronological order."""

    out: list = []
    for r in timeline:
        row = {
            "source": r["source"],
            "event": r["event"],
            "account": r.get("account_id") or "",
            "counterparty": r.get("counterparty") or "",
            "currency": r.get("currency") or "",
            "result": r.get("result") or "",
        }
        if out and out[-1] == row:
            continue  # collapse a run of identical consecutive rows
        out.append(row)
    return tuple(out)
