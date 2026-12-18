"""Read-only, deterministic extraction of realism-constraint outcomes from an
already-computed SimulationResult.

Everything here is pure aggregation over `sim_result.events` (the authoritative simulator
event log) -- no simulation is run, no business rule is recomputed. Used by
src/agents/validation_risk_agent.py to INDEPENDENTLY surface the four new realism
constraints (deferred credits, payment-rail cutoff misses, per-counterparty exposure,
FX/borrow notional rejections) from its own re-simulation of the winning chromosome.

Each function returns an empty tuple / empty structure when the corresponding realism
flag is off (no such events were ever emitted), so callers can invoke them
unconditionally.
"""

from src.data.enums import EventType, ObligationStatus
from src.data.scenario import effective_release_deadline
from src.data.schemas import MarketScenario, SimulationMetrics, SimulationResult


def deferred_credit_summary(sim_result: SimulationResult) -> tuple[dict, ...]:
    """One row per FUNDS_AVAILABLE event: a BORROW draw-down or FX settlement that was
    withheld until its processing/settlement delay elapsed (constraints 1/3/5)."""

    out = []
    for e in sim_result.events:
        if e.event_type != EventType.FUNDS_AVAILABLE:
            continue
        out.append({
            "kind": e.metadata.get("kind"),
            "account_id": e.account_id,
            "currency": e.currency.value if e.currency else None,
            "amount": e.amount,
            "origin_time": e.metadata.get("origin_time"),
            "available_time": e.timestamp,
        })
    return tuple(out)


def rail_cutoff_misses(scenario: MarketScenario, sim_result: SimulationResult) -> tuple[str, ...]:
    """Obligation ids that failed specifically because their payment-rail cutoff
    (constraint 2) closed before release. Detected independently from the simulator's
    own SETTLEMENT_BLOCKED description text, plus a defensive check for any obligation
    that somehow settled after its rail_cutoff."""

    if not scenario.realism.enable_payment_rail_cutoffs:
        return ()

    blocked_for_rail = {
        e.metadata.get("obligation_id")
        for e in sim_result.events
        if e.event_type == EventType.SETTLEMENT_BLOCKED
        and "payment-rail" in (e.description or "")
        and e.metadata.get("obligation_id")
    }

    settled_time = {
        e.metadata.get("obligation_id"): e.timestamp
        for e in sim_result.events
        if e.event_type == EventType.SETTLEMENT_RELEASED and e.metadata.get("obligation_id")
    }
    settled_late = {
        ob.obligation_id
        for ob in scenario.obligations
        if ob.rail_cutoff is not None
        and ob.obligation_id in settled_time
        and settled_time[ob.obligation_id] > ob.rail_cutoff
    }

    return tuple(sorted(blocked_for_rail | settled_late))


def counterparty_exposure_report(
    scenario: MarketScenario, sim_result: SimulationResult
) -> tuple[dict, ...]:
    """Replays peak gross exposure (outstanding borrow-from + lend-to) per bank from the
    BORROWED / BORROW_REPAID / LENT / LENDING_REPAID event stream and compares it against
    each configured CounterpartyLimit (constraint 4). Returns one row per bank that has a
    configured limit, flagging any whose independently-replayed peak exceeded it."""

    if not scenario.realism.enable_counterparty_limits or not scenario.counterparty_limits:
        return ()

    borrow_out: dict[str, float] = {}
    lend_out: dict[str, float] = {}
    peak: dict[str, float] = {b.bank_id: 0.0 for b in scenario.banks}

    for e in sorted(sim_result.events, key=lambda ev: ev.timestamp):
        bank = e.bank_id
        if bank is None or e.amount is None:
            continue
        if e.event_type == EventType.BORROWED:
            borrow_out[bank] = borrow_out.get(bank, 0.0) + e.amount
        elif e.event_type == EventType.BORROW_REPAID:
            borrow_out[bank] = max(0.0, borrow_out.get(bank, 0.0) - e.amount)
        elif e.event_type == EventType.LENT:
            lend_out[bank] = lend_out.get(bank, 0.0) + e.amount
        elif e.event_type == EventType.LENDING_REPAID:
            lend_out[bank] = max(0.0, lend_out.get(bank, 0.0) - e.amount)
        else:
            continue
        exposure = borrow_out.get(bank, 0.0) + lend_out.get(bank, 0.0)
        peak[bank] = max(peak.get(bank, 0.0), exposure)

    rows = []
    for limit in scenario.counterparty_limits:
        p = peak.get(limit.bank_id, 0.0)
        rows.append({
            "bank_id": limit.bank_id,
            "peak_exposure": p,
            "limit": limit.max_exposure,
            "breached": p > limit.max_exposure + 1e-6,
        })
    return tuple(rows)


def borrowing_utilization_report(
    scenario: MarketScenario, sim_result: SimulationResult
) -> tuple[dict, ...]:
    """Peak principal drawn from each borrowing facility, replayed from the
    BORROWED / BORROW_REPAID event stream, versus that facility's binding cap
    (min(max_amount, max_intraday_draw) -- the latter only when realism draw limits are
    on). One row per facility that was drawn on at least once. Pure aggregation over the
    event log; no simulation.

    Row: {facility_id, bank_id, currency, peak_drawn, max_amount, max_intraday_draw,
          binding_cap, utilization_pct}. utilization_pct is peak_drawn / binding_cap
          (0.0 when binding_cap <= 0)."""

    by_id = {f.facility_id: f for f in scenario.borrowing_facilities}
    draw_limits_on = scenario.realism.enable_borrow_draw_limits

    outstanding: dict[str, float] = {}
    peak: dict[str, float] = {}
    for e in sorted(sim_result.events, key=lambda ev: ev.timestamp):
        fid = e.metadata.get("facility_id")
        if fid is None or e.amount is None or fid not in by_id:
            continue
        if e.event_type == EventType.BORROWED:
            outstanding[fid] = outstanding.get(fid, 0.0) + e.amount
        elif e.event_type == EventType.BORROW_REPAID:
            outstanding[fid] = max(0.0, outstanding.get(fid, 0.0) - e.amount)
        else:
            continue
        peak[fid] = max(peak.get(fid, 0.0), outstanding[fid])

    rows = []
    for fid, pk in sorted(peak.items()):
        f = by_id[fid]
        cap = f.max_amount
        intraday = f.max_intraday_draw if (draw_limits_on and f.max_intraday_draw is not None) else None
        if intraday is not None:
            cap = min(cap, intraday)
        rows.append({
            "facility_id": fid,
            "bank_id": f.bank_id,
            "currency": f.currency.value,
            "peak_drawn": pk,
            "max_amount": f.max_amount,
            "max_intraday_draw": intraday,
            "binding_cap": cap,
            "utilization_pct": (pk / cap) if cap > 0 else 0.0,
        })
    return tuple(rows)


def deadline_pressure_report(
    scenario: MarketScenario, sim_result: SimulationResult
) -> tuple[dict, ...]:
    """For every obligation that reached SETTLED, how much release slack it had against
    its effective release deadline, and whether the settling account had received a
    DEFERRED credit (BORROW draw-down / FX settlement) at or before the settlement tick.

    Row: {obligation_id, account_id, settle_time, effective_release_deadline,
          slack_minutes, fed_by_deferred_credit}. slack_minutes < 0 would indicate a
          late settlement (the simulator makes that infeasible, so it should not occur);
          it is surfaced anyway rather than clamped."""

    settled_time = {
        e.metadata.get("obligation_id"): e.timestamp
        for e in sim_result.events
        if e.event_type == EventType.SETTLEMENT_RELEASED and e.metadata.get("obligation_id")
    }
    deferred_by_account: dict[str, list[int]] = {}
    for e in sim_result.events:
        if e.event_type == EventType.FUNDS_AVAILABLE and e.account_id is not None:
            deferred_by_account.setdefault(e.account_id, []).append(e.timestamp)

    status = sim_result.final_state.obligation_status
    rows = []
    for ob in scenario.obligations:
        if status.get(ob.obligation_id) != ObligationStatus.SETTLED:
            continue
        st = settled_time.get(ob.obligation_id)
        if st is None:
            continue
        eff = effective_release_deadline(scenario, ob)
        fed = any(t <= st for t in deferred_by_account.get(ob.account_id, ()))
        rows.append({
            "obligation_id": ob.obligation_id,
            "account_id": ob.account_id,
            "settle_time": st,
            "effective_release_deadline": eff,
            "slack_minutes": eff - st,
            "fed_by_deferred_credit": fed,
        })
    return tuple(sorted(rows, key=lambda r: r["slack_minutes"]))


def economic_outcome(metrics: SimulationMetrics, include_penalties: bool = False) -> float:
    """Aggregate economic outcome (signed; negative = loss). By default this is the
    financing/FX P&L only -- lending income minus borrowing cost, transfer cost and FX
    cost -- because threshold penalties and liquidity shortfall are material-risk items
    gated by their OWN escalation rules. Set include_penalties=True to fold them in.

    This is deliberately an AGGREGATE: a strategy that pays an ordinary borrowing or FX
    cost is not "a loss" here as long as it earns at least as much back."""

    outcome = (
        metrics.total_lending_income
        - metrics.total_borrowing_cost
        - metrics.transfer_cost
        - metrics.fx_cost
    )
    if include_penalties:
        outcome -= metrics.threshold_penalties
        outcome -= metrics.liquidity_shortfall
    return outcome


def notional_rejections(sim_result: SimulationResult) -> tuple[str, ...]:
    """Compact labels for actions rejected on a realism notional/limit rule -- FX route
    max_notional (constraint 5), borrow intraday-draw limit (constraint 3), or a
    counterparty exposure cap (constraint 4)."""

    realism_reasons = {
        "fx_notional_limit_exceeded",
        "intraday_draw_limit_exceeded",
        "counterparty_exposure_exceeded",
    }
    out = []
    for e in sim_result.events:
        if e.event_type != EventType.ACTION_REJECTED:
            continue
        reason = e.metadata.get("reason")
        if reason not in realism_reasons:
            continue
        amt = f"{e.amount:,.2f}" if e.amount is not None else "?"
        out.append(f"{e.metadata.get('action_type', '?')} {amt} rejected ({reason}) at t={e.timestamp}")
    return tuple(out)
