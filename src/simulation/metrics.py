"""Derives SimulationMetrics purely from a SimulationResult (the event log, balance
timeline, and final state). No scoring/weighting happens here -- that is the fitness
engine's job (src/optimization/fitness.py). This module only measures what happened.

Known simplification: several metrics (final_cash_position, idle_cash) sum raw amounts
across accounts that may be denominated in different currencies. This is acceptable for
a single-desk prototype where these are secondary/reporting metrics, not primary fitness
drivers, and is documented in README.md.
"""

from src.data.enums import EventType, ObligationStatus
from src.data.schemas import MarketScenario, SimulationMetrics, SimulationResult


def compute_metrics(scenario: MarketScenario, result: SimulationResult) -> SimulationMetrics:
    events = result.events
    state = result.final_state

    def sum_meta(event_type: EventType, key: str) -> float:
        return sum(e.metadata.get(key, 0.0) for e in events if e.event_type == event_type)

    def count(event_type: EventType) -> int:
        return sum(1 for e in events if e.event_type == event_type)

    total_borrowing_cost = sum_meta(EventType.BORROWED, "cost")
    total_lending_income = sum_meta(EventType.LENT, "income")
    threshold_penalties = sum(e.amount for e in events if e.event_type == EventType.PENALTY_APPLIED)
    transfer_cost = sum_meta(EventType.TRANSFER, "cost")
    fx_cost = sum_meta(EventType.FX_CONVERSION, "cost")
    liquidity_shortfall = sum(e.amount for e in events if e.event_type == EventType.LIQUIDITY_SHORTAGE)

    # Peak external borrowing outstanding at any single point in time, replayed
    # chronologically from BORROWED/BORROW_REPAID events.
    running = 0.0
    peak_cash_usage = 0.0
    for e in sorted(events, key=lambda ev: ev.timestamp):
        if e.event_type == EventType.BORROWED:
            running += e.amount
        elif e.event_type == EventType.BORROW_REPAID:
            running -= e.amount
        peak_cash_usage = max(peak_cash_usage, running)

    accounts = scenario.accounts
    final_balances = state.balances

    # minimum_cash_buffer is an INTRADAY metric, not an end-of-day one: it is the worst
    # (balance - min_threshold) seen at ANY snapshot in result.balance_timeline, across
    # all accounts. balance_timeline is recorded once per simulated timeline tick in
    # src/simulation/simulator.py, AFTER every balance-changing event at that tick has
    # already been applied (cash flows, BORROW/REPAY, LEND/WITHDRAW_LENDING, TRANSFER,
    # FX_CONVERT, and SETTLE all mutate state.balances before the snapshot is taken --
    # see simulator.py's per-tick loop) -- so it already reflects every kind of balance
    # change, not just cash flows. A plan can dip an account far below its threshold
    # mid-day and fully recover by day end; using only final_balances here would hide
    # that dip entirely, which is wrong for an intraday liquidity metric.
    account_thresholds = {a.account_id: a.min_threshold for a in accounts}
    buffer_values = [
        balances[account_id] - threshold
        for _, balances in result.balance_timeline
        for account_id, threshold in account_thresholds.items()
    ]
    minimum_cash_buffer = min(buffer_values) if buffer_values else 0.0

    idle_cash = sum(max(0.0, final_balances[a.account_id] - a.min_threshold) for a in accounts)
    total_lent = sum(e.amount for e in events if e.event_type == EventType.LENT)
    cash_utilization = total_lent / (total_lent + idle_cash) if (total_lent + idle_cash) > 0 else 0.0

    ratios = [
        final_balances[a.account_id] / a.min_threshold
        for a in accounts
        if a.min_threshold > 0
    ]
    liquidity_ratio = sum(ratios) / len(ratios) if ratios else 0.0

    settlement_obligations_met = sum(
        1 for status in state.obligation_status.values() if status == ObligationStatus.SETTLED
    )
    unfunded_obligations = sum(
        1 for status in state.obligation_status.values() if status == ObligationStatus.UNFUNDED_AT_CUTOFF
    )
    cutoff_violations = count(EventType.CUTOFF_REACHED)
    hard_constraint_violations = unfunded_obligations

    final_cash_position = sum(final_balances.values())

    return SimulationMetrics(
        total_borrowing_cost=total_borrowing_cost,
        total_lending_income=total_lending_income,
        net_financing_cost=total_borrowing_cost - total_lending_income,
        threshold_penalties=threshold_penalties,
        transfer_cost=transfer_cost,
        fx_cost=fx_cost,
        liquidity_shortfall=liquidity_shortfall,
        minimum_cash_buffer=minimum_cash_buffer,
        peak_cash_usage=peak_cash_usage,
        idle_cash=idle_cash,
        cash_utilization=cash_utilization,
        liquidity_ratio=liquidity_ratio,
        number_of_borrow_operations=count(EventType.BORROWED),
        number_of_lending_operations=count(EventType.LENT),
        number_of_transfers=count(EventType.TRANSFER),
        number_of_fx_conversions=count(EventType.FX_CONVERSION),
        number_of_rejected_actions=count(EventType.ACTION_REJECTED),
        settlement_obligations_met=settlement_obligations_met,
        hard_constraint_violations=hard_constraint_violations,
        cutoff_violations=cutoff_violations,
        unfunded_obligations=unfunded_obligations,
        final_cash_position=final_cash_position,
    )
