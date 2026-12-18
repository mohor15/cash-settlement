"""Discrete simulation clock: builds the sorted list of timestamps the simulator must
stop at (cash flow times, obligation windows, and every scheduled plan-action time).

When realism.enable_processing_delays is on, the exact maturity time of every BORROW
draw-down (action.time + facility.processing_delay_minutes) and every FX settlement
(action.time + fx_rate.settlement_delay_minutes) is added as a stop, so a deferred
credit becomes available at precisely the right minute rather than at whatever unrelated
timeline tick happens to come next. With the flag off this loop is skipped entirely and
the timeline is byte-identical to before."""

from src.data.enums import ActionType
from src.data.scenario import find_fx_rate, get_account, get_borrowing_facility
from src.data.schemas import CashManagementPlan, MarketScenario


def build_event_timeline(scenario: MarketScenario, plan: CashManagementPlan) -> list[int]:
    times: set[int] = {scenario.start_time, scenario.end_time}
    for cf in scenario.cash_flows:
        times.add(cf.time)
    for ob in scenario.obligations:
        times.add(ob.earliest_time)
        times.add(ob.deadline)
        times.add(ob.hard_cutoff)
        if scenario.realism.enable_payment_rail_cutoffs and ob.rail_cutoff is not None:
            times.add(ob.rail_cutoff)
    for decision in plan.obligation_decisions:
        times.add(decision.execute_time)
    for action in plan.actions:
        times.add(action.time)
    for cutoff in scenario.cutoff_rules:
        times.add(cutoff.cutoff_time)

    if scenario.realism.enable_processing_delays:
        for action in plan.actions:
            if action.action_type == ActionType.BORROW and action.facility_id:
                try:
                    delay = get_borrowing_facility(scenario, action.facility_id).processing_delay_minutes
                except KeyError:
                    delay = 0
                if delay:
                    times.add(action.time + delay)
            elif action.action_type == ActionType.FX_CONVERT and action.source_account_id and action.dest_account_id:
                try:
                    src_ccy = get_account(scenario, action.source_account_id).currency
                    dst_ccy = get_account(scenario, action.dest_account_id).currency
                except KeyError:
                    continue
                fx = find_fx_rate(scenario, src_ccy, dst_ccy)
                if fx is not None and fx.settlement_delay_minutes:
                    times.add(action.time + fx.settlement_delay_minutes)

    return sorted(t for t in times if scenario.start_time <= t <= scenario.end_time)
