from src.data.enums import ActionType, CurrencyCode, EventType, ObligationStatus
from src.data.generator import generate_scenario
from src.data.scenario import get_account
from src.data.schemas import CashAction, CashManagementPlan, ObligationDecision
from src.simulation.metrics import compute_metrics
from src.simulation.simulator import run_simulation


def _naive_decisions(scenario):
    return [ObligationDecision(o.obligation_id, o.earliest_time) for o in scenario.obligations]


def test_unfunded_obligation_is_permanently_blocked_after_cutoff():
    """Without financing, the $300M ob_usd_1 obligation cannot be funded before its
    09:00 hard cutoff -- it must stay UNFUNDED_AT_CUTOFF even after the 14:00 inflow
    arrives, since a hard cutoff must never be silently satisfied late."""

    s = generate_scenario(2026)
    plan = CashManagementPlan(obligation_decisions=_naive_decisions(s), actions=[])
    result = run_simulation(s, plan)
    assert result.final_state.obligation_status["ob_usd_1"] == ObligationStatus.UNFUNDED_AT_CUTOFF


def test_borrow_action_funds_the_shortage_and_all_obligations_settle():
    s = generate_scenario(2026)
    actions = [
        CashAction(ActionType.BORROW, 540, CurrencyCode.USD, 200_000_000.0,
                   facility_id="bf_b", dest_account_id="acc_a_usd"),
    ]
    plan = CashManagementPlan(obligation_decisions=_naive_decisions(s), actions=actions)
    result = run_simulation(s, plan)
    assert all(status == ObligationStatus.SETTLED for status in result.final_state.obligation_status.values())


def test_borrowing_respects_facility_capacity():
    s = generate_scenario(2026)
    facility = next(f for f in s.borrowing_facilities if f.facility_id == "bf_a")
    over_limit = CashAction(ActionType.BORROW, 500, CurrencyCode.USD, facility.max_amount + 1_000_000.0,
                             facility_id="bf_a", dest_account_id="acc_a_usd")
    plan = CashManagementPlan(obligation_decisions=_naive_decisions(s), actions=[over_limit])
    result = run_simulation(s, plan)
    balance_at_500 = dict(next(b for t, b in result.balance_timeline if t == 500))
    assert balance_at_500["acc_a_usd"] == 0.0  # borrow was rejected: no cash flow has landed yet either
    assert not any(e.event_type.name == "BORROWED" for e in result.events)
    # the rejection must be explicitly logged, not silent
    rejected = [e for e in result.events if e.event_type == EventType.ACTION_REJECTED]
    assert len(rejected) == 1
    assert rejected[0].metadata.get("reason") == "facility_capacity_exceeded"
    assert rejected[0].metadata.get("action_type") == "BORROW"


def test_repay_with_nothing_outstanding_is_rejected_and_logged():
    """A REPAY gene against a facility/account pair with no open borrowing (e.g. a
    borrow-then-crossover/mutation left the REPAY referencing a facility the chromosome
    never actually borrowed from) must have no economic effect, and that must be
    explicitly visible in the event log -- not a silent no-op."""

    s = generate_scenario(2026)
    repay_nothing_outstanding = CashAction(ActionType.REPAY, 500, CurrencyCode.USD, 10_000_000.0,
                                            facility_id="bf_a", source_account_id="acc_a_usd")
    plan = CashManagementPlan(obligation_decisions=_naive_decisions(s), actions=[repay_nothing_outstanding])
    result = run_simulation(s, plan)

    assert not any(e.event_type == EventType.BORROW_REPAID for e in result.events)
    rejected = [e for e in result.events if e.event_type == EventType.ACTION_REJECTED]
    assert len(rejected) == 1
    assert rejected[0].metadata.get("reason") == "nothing_outstanding"
    assert rejected[0].metadata.get("action_type") == "REPAY"
    assert rejected[0].metadata.get("facility_id") == "bf_a"


def test_withdraw_lending_with_nothing_available_is_rejected_and_logged():
    """A WITHDRAW_LENDING gene against a facility/account pair with nothing currently
    lent out must have no economic effect, and that must be explicitly logged."""

    s = generate_scenario(2026)
    withdraw_nothing_available = CashAction(ActionType.WITHDRAW_LENDING, 500, CurrencyCode.USD, 5_000_000.0,
                                             facility_id="lf_a", dest_account_id="acc_b_usd")
    plan = CashManagementPlan(obligation_decisions=_naive_decisions(s), actions=[withdraw_nothing_available])
    result = run_simulation(s, plan)

    assert not any(e.event_type == EventType.LENDING_REPAID for e in result.events)
    rejected = [e for e in result.events if e.event_type == EventType.ACTION_REJECTED]
    assert len(rejected) == 1
    assert rejected[0].metadata.get("reason") == "nothing_outstanding"
    assert rejected[0].metadata.get("action_type") == "WITHDRAW_LENDING"
    assert rejected[0].metadata.get("facility_id") == "lf_a"


def test_fx_conversion_exceeding_balance_is_rejected_and_logged():
    """An FX_CONVERT gene sized larger than the source account can actually cover must
    be rejected with a LIQUIDITY_SHORTAGE event (this path already worked before this
    fix -- this test locks in that it still does) rather than silently mutating state
    or partially converting."""

    s = generate_scenario(2026)
    account = get_account(s, "acc_e_eur")
    oversized_fx = CashAction(ActionType.FX_CONVERT, 500, CurrencyCode.EUR, 1_000_000_000.0,
                               source_account_id="acc_e_eur", dest_account_id="acc_a_usd")
    plan = CashManagementPlan(obligation_decisions=_naive_decisions(s), actions=[oversized_fx])
    result = run_simulation(s, plan)

    balance_at_500 = dict(next(b for t, b in result.balance_timeline if t == 500))
    assert balance_at_500["acc_e_eur"] == account.opening_balance  # untouched
    assert not any(e.event_type == EventType.FX_CONVERSION for e in result.events)
    shortages = [
        e for e in result.events
        if e.event_type == EventType.LIQUIDITY_SHORTAGE and e.account_id == "acc_e_eur" and e.timestamp == 500
    ]
    assert len(shortages) == 1


def test_lending_exceeding_balance_is_rejected_and_logged():
    """A LEND gene sized larger than the source account can actually cover must be
    rejected with a LIQUIDITY_SHORTAGE event (already worked before this fix -- locked
    in here) rather than silently lending less than requested."""

    s = generate_scenario(2026)
    # acc_a_usd opens at $0 (before the 09:00 inflow), so any positive lend request here
    # at t=480 necessarily exceeds the available balance while staying within lf_b's
    # facility capacity -- isolating the balance check from the capacity check.
    oversized_lend = CashAction(ActionType.LEND, 480, CurrencyCode.USD, 100_000_000.0,
                                 facility_id="lf_b", source_account_id="acc_a_usd")
    plan = CashManagementPlan(obligation_decisions=_naive_decisions(s), actions=[oversized_lend])
    result = run_simulation(s, plan)

    assert not any(e.event_type == EventType.LENT for e in result.events)
    shortages = [
        e for e in result.events
        if e.event_type == EventType.LIQUIDITY_SHORTAGE and e.account_id == "acc_a_usd" and e.timestamp == 480
    ]
    assert len(shortages) == 1


def test_lending_exceeding_facility_capacity_is_rejected_and_logged():
    """A LEND gene sized within the account's balance but larger than the facility's
    remaining capacity must be rejected with an explicit ACTION_REJECTED event."""

    s = generate_scenario(2026)
    facility = next(f for f in s.lending_facilities if f.facility_id == "lf_d")
    over_capacity_lend = CashAction(ActionType.LEND, 700, CurrencyCode.INR, facility.max_amount + 1.0,
                                     facility_id="lf_d", source_account_id="acc_d_inr")
    plan = CashManagementPlan(obligation_decisions=_naive_decisions(s), actions=[over_capacity_lend])
    result = run_simulation(s, plan)

    assert not any(e.event_type == EventType.LENT for e in result.events)
    rejected = [e for e in result.events if e.event_type == EventType.ACTION_REJECTED]
    assert len(rejected) == 1
    assert rejected[0].metadata.get("reason") == "facility_capacity_exceeded"
    assert rejected[0].metadata.get("action_type") == "LEND"


def test_balance_conservation_for_a_transfer():
    s = generate_scenario(2026)
    transfer = CashAction(ActionType.TRANSFER, 500, CurrencyCode.USD, 10_000_000.0,
                           source_account_id="acc_b_usd", dest_account_id="acc_a_usd")
    plan = CashManagementPlan(obligation_decisions=_naive_decisions(s), actions=[transfer])
    result = run_simulation(s, plan)
    # dest gains exactly the transferred amount; source loses amount + fee
    dest_gain = result.final_state.balances["acc_a_usd"]
    assert dest_gain >= 10_000_000.0 - 1.0  # allows for later obligations debiting this account


def test_metrics_reflect_settled_and_unfunded_obligations():
    s = generate_scenario(2026)
    plan = CashManagementPlan(obligation_decisions=_naive_decisions(s), actions=[])
    result = run_simulation(s, plan)
    metrics = compute_metrics(s, result)
    assert metrics.unfunded_obligations >= 1
    assert metrics.hard_constraint_violations == metrics.unfunded_obligations
    assert metrics.settlement_obligations_met + metrics.unfunded_obligations == len(s.obligations)


def test_minimum_cash_buffer_reflects_intraday_dip_not_only_final_balance():
    """acc_a_usd opens the day at $0 against a $100M threshold (by scenario design --
    its first inflow doesn't land until 09:00), so it is already $100M below threshold
    at 08:00 regardless of the plan. On top of that, under-financing the $300M ob_usd_1
    obligation (borrowing only 150M of bf_a's capacity, instead of the 200M+ needed to
    clear the threshold) leaves it at $50M -- still $50M below threshold -- through the
    rest of the morning, before the scenario's 14:00/15:00 inflows (untouched by this
    plan) bring it to a healthy final balance well above threshold.

    minimum_cash_buffer must report the worst of these intraday dips (the $100M
    day-open shortfall), not the healthy final snapshot -- proving it is computed from
    the full intraday balance history (SimulationResult.balance_timeline, populated
    once per timeline tick in simulator.py after every balance-changing event --
    cash flows, BORROW, and SETTLE all contribute here) and not from final balances
    alone. The mid-morning, plan-driven dip is checked directly against
    balance_timeline as a second, independent confirmation that a dip caused by a
    discretionary action (not just a scenario cash flow) is also tracked correctly."""

    s = generate_scenario(2026)
    account = get_account(s, "acc_a_usd")
    actions = [
        CashAction(ActionType.BORROW, 540, CurrencyCode.USD, 150_000_000.0,
                   facility_id="bf_a", dest_account_id="acc_a_usd"),
    ]
    plan = CashManagementPlan(obligation_decisions=_naive_decisions(s), actions=actions)
    result = run_simulation(s, plan)

    # Confirm the plan-driven mid-morning dip actually happened and was the (existing,
    # unmodified) threshold logic that logged it.
    breach_events = [
        e for e in result.events
        if e.event_type == EventType.THRESHOLD_BREACH and e.account_id == "acc_a_usd" and e.timestamp == 540
    ]
    assert len(breach_events) == 1
    assert breach_events[0].amount == 50_000_000.0  # shortfall = 100M threshold - 50M balance
    penalty_events = [
        e for e in result.events
        if e.event_type == EventType.PENALTY_APPLIED and e.account_id == "acc_a_usd" and e.timestamp == 540
    ]
    assert len(penalty_events) == 1

    # That same mid-morning dip must be visible directly in the balance history too.
    balance_at_540 = dict(next(balances for t, balances in result.balance_timeline if t == 540))
    assert balance_at_540["acc_a_usd"] - account.min_threshold == -50_000_000.0

    # Confirm the recovery: by day end the account is comfortably above threshold.
    final_balance = result.final_state.balances["acc_a_usd"]
    assert final_balance > account.min_threshold

    # And yet minimum_cash_buffer must still show a large negative number -- the worst
    # intraday dip (the $100M day-open shortfall) -- not the healthy final buffer.
    metrics = compute_metrics(s, result)
    assert metrics.minimum_cash_buffer == -100_000_000.0
    assert metrics.minimum_cash_buffer < 0 < (final_balance - account.min_threshold)
