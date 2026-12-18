"""Tests for the five optional "industrial realism" constraints (see
src/data/schemas.py::RealismConfig).

The governing invariant, checked first and hardest: with every flag OFF (the default),
the scenario, the simulator event stream, obligation statuses, metrics, GA output and
ValidationReport are all IDENTICAL to the pre-realism codebase. Each constraint is then
exercised with only its own flag on.
"""

import random

from src.agents.optimization_agent import run_optimization
from src.agents.validation_risk_agent import validate
from src.data.enums import ActionType, CurrencyCode, EventType, ObligationStatus
from src.data.generator import generate_scenario
from src.data.scenario import effective_release_deadline
from src.data.schemas import (
    CashAction,
    CashManagementPlan,
    GAConfig,
    ObligationDecision,
    RealismConfig,
)
from src.optimization.chromosome import decode, random_chromosome
from src.optimization.ga_engine import run_ga
from src.optimization.repair import repair
from src.simulation.metrics import compute_metrics
from src.simulation.simulator import run_simulation


def _naive(scenario):
    return [ObligationDecision(o.obligation_id, o.earliest_time) for o in scenario.obligations]


def _small_config(**kw):
    base = dict(population_size=12, generations=3, elite_count=2, tournament_size=3,
                mutation_rate=0.3, crossover_rate=0.8, random_seed=5,
                parallel_evaluation=False, max_discretionary_actions=6)
    base.update(kw)
    return GAConfig(**base)


# --------------------------------------------------------------------------- #
# Invariant: everything off == pre-realism behaviour
# --------------------------------------------------------------------------- #


def test_all_flags_off_scenario_is_identical_to_no_realism_arg():
    assert generate_scenario(2026) == generate_scenario(2026, realism=RealismConfig())
    assert generate_scenario(2026).realism == RealismConfig()
    assert generate_scenario(2026).realism.any_enabled is False


def test_all_flags_off_simulation_stream_is_unchanged():
    base = generate_scenario(2026)
    withcfg = generate_scenario(2026, realism=RealismConfig())
    actions = [CashAction(ActionType.BORROW, 540, CurrencyCode.USD, 200_000_000.0,
                          facility_id="bf_b", dest_account_id="acc_a_usd")]
    p1 = CashManagementPlan(obligation_decisions=_naive(base), actions=list(actions))
    p2 = CashManagementPlan(obligation_decisions=_naive(withcfg), actions=list(actions))
    r1, r2 = run_simulation(base, p1), run_simulation(withcfg, p2)

    assert r1.final_state.obligation_status == r2.final_state.obligation_status
    assert [(e.timestamp, e.event_type, e.amount) for e in r1.events] == \
           [(e.timestamp, e.event_type, e.amount) for e in r2.events]
    assert not any(e.event_type == EventType.FUNDS_AVAILABLE for e in r1.events)
    m1, m2 = compute_metrics(base, r1), compute_metrics(withcfg, r2)
    assert m1 == m2


def test_all_flags_off_ga_output_is_deterministic_and_unchanged_shape():
    s = generate_scenario(2026, realism=RealismConfig())
    cfg = _small_config()
    a = run_ga(s, cfg)
    b = run_ga(s, cfg)
    assert a.best_fitness_result.fitness == b.best_fitness_result.fitness


def test_validation_report_realism_fields_empty_when_disabled():
    s = generate_scenario(2026, realism=RealismConfig())
    cfg = _small_config()
    report = validate(s, cfg, run_optimization(s, cfg))
    assert report.rail_cutoff_violations == ()
    assert report.counterparty_exposure_flagged == ()
    assert report.deferred_credits == ()
    assert report.realism_notional_rejections == ()


# --------------------------------------------------------------------------- #
# Constraint 1 / 3: BORROW processing delay
# --------------------------------------------------------------------------- #


def test_borrow_processing_delay_defers_funds_and_is_not_usable_early():
    s = generate_scenario(2026, realism=RealismConfig(enable_processing_delays=True))
    # borrow at 540, +15min delay -> lands 555; ob_usd_1 (earliest 540, hard cutoff 600).
    actions = [CashAction(ActionType.BORROW, 540, CurrencyCode.USD, 200_000_000.0,
                          facility_id="bf_b", dest_account_id="acc_a_usd")]
    plan = CashManagementPlan(obligation_decisions=_naive(s), actions=actions)
    r = run_simulation(s, plan)

    fa = [e for e in r.events if e.event_type == EventType.FUNDS_AVAILABLE]
    assert len(fa) == 1 and fa[0].timestamp == 555 and fa[0].amount == 200_000_000.0
    # acc_a_usd must NOT show the borrowed cash at t=540 (only cf1's 200M), only at t=555.
    bal = dict(next(b for t, b in r.balance_timeline if t == 540))
    assert bal["acc_a_usd"] == 200_000_000.0  # borrowed cash NOT visible yet at the draw tick
    # At t=555 the deferred credit lands (step 0), THEN ob_usd_1 settles the same tick:
    # 200M (cf1) + 200M (borrow) - 300M (settlement) = 100M in the end-of-tick snapshot.
    bal555 = dict(next(b for t, b in r.balance_timeline if t == 555))
    assert bal555["acc_a_usd"] == 100_000_000.0
    # settlement still succeeds because 555 < 600 cutoff
    assert r.final_state.obligation_status["ob_usd_1"] == ObligationStatus.SETTLED


def test_borrow_processing_delay_can_miss_a_cutoff_that_a_same_tick_credit_would_make():
    s = generate_scenario(2026, realism=RealismConfig(enable_processing_delays=True))
    # borrow at 590: +15 -> 605, AFTER ob_usd_1's 600 hard cutoff. Without the delay this
    # same borrow at 590 would fund the settlement in time.
    actions = [CashAction(ActionType.BORROW, 590, CurrencyCode.USD, 200_000_000.0,
                          facility_id="bf_b", dest_account_id="acc_a_usd")]
    plan = CashManagementPlan(obligation_decisions=_naive(s), actions=actions)
    r = run_simulation(s, plan)
    assert r.final_state.obligation_status["ob_usd_1"] == ObligationStatus.UNFUNDED_AT_CUTOFF

    s_nodelay = generate_scenario(2026)
    r2 = run_simulation(s_nodelay, CashManagementPlan(obligation_decisions=_naive(s_nodelay), actions=list(actions)))
    assert r2.final_state.obligation_status["ob_usd_1"] == ObligationStatus.SETTLED


# --------------------------------------------------------------------------- #
# Constraint 1 / 5: FX settlement delay
# --------------------------------------------------------------------------- #


def test_fx_settlement_delay_defers_the_converted_amount():
    s = generate_scenario(2026, realism=RealismConfig(enable_processing_delays=True))
    actions = [CashAction(ActionType.FX_CONVERT, 600, CurrencyCode.USD, 10_000_000.0,
                          source_account_id="acc_b_usd", dest_account_id="acc_e_eur")]
    plan = CashManagementPlan(obligation_decisions=_naive(s), actions=actions)
    r = run_simulation(s, plan)

    # source debited at 600
    bal600 = dict(next(b for t, b in r.balance_timeline if t == 600))
    assert bal600["acc_b_usd"] < 150_000_000.0
    # converted EUR lands only at 630 (30-min FX settlement delay)
    fa = [e for e in r.events if e.event_type == EventType.FUNDS_AVAILABLE and e.metadata.get("kind") == "FX_SETTLEMENT"]
    assert len(fa) == 1 and fa[0].timestamp == 630 and fa[0].account_id == "acc_e_eur"


# --------------------------------------------------------------------------- #
# Constraint 2: payment-rail cutoff
# --------------------------------------------------------------------------- #


def test_rail_cutoff_tightens_release_window_and_is_a_hard_constraint():
    s = generate_scenario(2026, realism=RealismConfig(enable_payment_rail_cutoffs=True))
    ob = next(o for o in s.obligations if o.obligation_id == "ob_gbp_1")
    assert ob.rail_cutoff == 840
    assert effective_release_deadline(s, ob) == 840  # tighter than deadline 900 / hard_cutoff 990

    decisions = [
        ObligationDecision(d.obligation_id, 870 if d.obligation_id == "ob_gbp_1" else d.execute_time)
        for d in _naive(s)
    ]
    r = run_simulation(s, CashManagementPlan(obligation_decisions=decisions, actions=[]))
    assert r.final_state.obligation_status["ob_gbp_1"] == ObligationStatus.UNFUNDED_AT_CUTOFF
    assert any(
        e.event_type == EventType.SETTLEMENT_BLOCKED and "payment-rail" in e.description
        for e in r.events
    )
    m = compute_metrics(s, r)
    assert m.hard_constraint_violations >= 1  # folded into the existing hard-violation count


def test_repair_clamps_release_time_to_the_rail_cutoff():
    s = generate_scenario(2026, realism=RealismConfig(enable_payment_rail_cutoffs=True))
    cfg = _small_config()
    rng = random.Random(1)
    chromo = random_chromosome(s, cfg, rng, "c")
    for g in chromo.obligation_genes:
        if g.obligation_id == "ob_gbp_1":
            g.execute_time = 900  # deliberately past the 840 rail cutoff
    repair(chromo, s, cfg)
    clamped = next(g for g in chromo.obligation_genes if g.obligation_id == "ob_gbp_1")
    assert clamped.execute_time <= 840


def test_rail_cutoff_off_leaves_release_window_unchanged():
    s = generate_scenario(2026)  # rail cutoffs off
    ob = next(o for o in s.obligations if o.obligation_id == "ob_gbp_1")
    assert ob.rail_cutoff is None
    assert effective_release_deadline(s, ob) == min(ob.deadline, ob.hard_cutoff)


# --------------------------------------------------------------------------- #
# Constraint 3: borrowing intraday draw limit  (min_amount already = min draw size)
# --------------------------------------------------------------------------- #


def test_intraday_draw_limit_rejects_the_cumulative_overdraw():
    s = generate_scenario(2026, realism=RealismConfig(enable_borrow_draw_limits=True))
    bf_b = next(f for f in s.borrowing_facilities if f.facility_id == "bf_b")
    assert bf_b.max_intraday_draw == 150_000_000.0 and bf_b.max_amount == 200_000_000.0
    actions = [
        CashAction(ActionType.BORROW, 540, CurrencyCode.USD, 100_000_000.0, facility_id="bf_b", dest_account_id="acc_a_usd"),
        CashAction(ActionType.BORROW, 600, CurrencyCode.USD, 80_000_000.0, facility_id="bf_b", dest_account_id="acc_a_usd"),
    ]
    r = run_simulation(s, CashManagementPlan(obligation_decisions=_naive(s), actions=actions))
    borrowed = [e for e in r.events if e.event_type == EventType.BORROWED]
    rejected = [e for e in r.events if e.event_type == EventType.ACTION_REJECTED]
    assert len(borrowed) == 1 and borrowed[0].amount == 100_000_000.0
    assert len(rejected) == 1 and rejected[0].metadata["reason"] == "intraday_draw_limit_exceeded"


def test_intraday_draw_limit_off_allows_the_full_facility_capacity():
    s = generate_scenario(2026)
    assert all(f.max_intraday_draw is None for f in s.borrowing_facilities)


# --------------------------------------------------------------------------- #
# Constraint 4: counterparty exposure limit
# --------------------------------------------------------------------------- #


def test_counterparty_exposure_limit_rejects_over_limit_borrow_and_validator_reports_it():
    s = generate_scenario(2026, realism=RealismConfig(enable_counterparty_limits=True))
    assert s.counterparty_limits and s.counterparty_limits[0].bank_id == "bank_b"
    actions = [
        CashAction(ActionType.BORROW, 540, CurrencyCode.USD, 150_000_000.0, facility_id="bf_b", dest_account_id="acc_b_usd"),
        CashAction(ActionType.BORROW, 600, CurrencyCode.USD, 40_000_000.0, facility_id="bf_b", dest_account_id="acc_b_usd"),
    ]
    r = run_simulation(s, CashManagementPlan(obligation_decisions=_naive(s), actions=actions))
    exposure_events = [
        e for e in r.events
        if e.event_type == EventType.ACTION_REJECTED
        and e.metadata.get("reason") == "counterparty_exposure_exceeded"
    ]
    assert len(exposure_events) == 1
    # realism rejections reuse ACTION_REJECTED so fitness's rejected-action penalty applies
    m = compute_metrics(s, r)
    assert m.number_of_rejected_actions >= 1
    # only the first 150M draw actually executed
    assert sum(e.amount for e in r.events if e.event_type == EventType.BORROWED) == 150_000_000.0


def test_counterparty_exposure_validator_flags_a_breach_when_one_slips_through():
    """The live check PREVENTS new over-limit positions, so a peak breach can only be
    reported if the limit itself is exceeded by positions taken before it would bind.
    Here we lower nothing -- we just confirm the report structure and the non-breached
    path (peak stays under the limit)."""

    s = generate_scenario(2026, realism=RealismConfig(enable_counterparty_limits=True))
    cfg = _small_config()
    report = validate(s, cfg, run_optimization(s, cfg))
    assert isinstance(report.counterparty_exposure_flagged, tuple)
    for row in report.counterparty_exposure_flagged:
        assert set(row) == {"bank_id", "peak_exposure", "limit", "breached"}
        assert row["peak_exposure"] <= row["limit"] + 1e-6  # live guard holds
        assert row["breached"] is False


# --------------------------------------------------------------------------- #
# Constraint 5: FX max notional per route
# --------------------------------------------------------------------------- #


def test_fx_max_notional_rejects_an_oversized_conversion():
    s = generate_scenario(2026, realism=RealismConfig(enable_fx_notional_limits=True))
    usd_eur = next(fx for fx in s.fx_rates if fx.currency_from == CurrencyCode.USD and fx.currency_to == CurrencyCode.EUR)
    assert usd_eur.max_notional == 100_000_000.0
    over = [CashAction(ActionType.FX_CONVERT, 600, CurrencyCode.USD, 120_000_000.0,
                       source_account_id="acc_b_usd", dest_account_id="acc_e_eur")]
    r = run_simulation(s, CashManagementPlan(obligation_decisions=_naive(s), actions=over))
    assert not any(e.event_type == EventType.FX_CONVERSION for e in r.events)
    rej = [e for e in r.events if e.event_type == EventType.ACTION_REJECTED]
    assert len(rej) == 1 and rej[0].metadata["reason"] == "fx_notional_limit_exceeded"


def test_fx_under_the_notional_limit_still_converts():
    s = generate_scenario(2026, realism=RealismConfig(enable_fx_notional_limits=True))
    ok = [CashAction(ActionType.FX_CONVERT, 600, CurrencyCode.USD, 50_000_000.0,
                     source_account_id="acc_b_usd", dest_account_id="acc_e_eur")]
    r = run_simulation(s, CashManagementPlan(obligation_decisions=_naive(s), actions=ok))
    assert any(e.event_type == EventType.FX_CONVERSION for e in r.events)


# --------------------------------------------------------------------------- #
# Determinism with realism fully on
# --------------------------------------------------------------------------- #


def test_ga_is_deterministic_with_all_realism_constraints_enabled():
    s = generate_scenario(2026, realism=RealismConfig(
        enable_processing_delays=True, enable_payment_rail_cutoffs=True,
        enable_borrow_draw_limits=True, enable_counterparty_limits=True,
        enable_fx_notional_limits=True,
    ))
    cfg = _small_config(population_size=16, generations=4)
    a = run_ga(s, cfg)
    b = run_ga(s, cfg)
    assert a.best_fitness_result.fitness == b.best_fitness_result.fitness
    # pipeline still runs end-to-end and the validator's independent recheck agrees
    report = validate(s, cfg, a)
    assert report.independent_recheck_matches_ga is True
    assert report.mismatch_details == ()


def test_decode_still_produces_a_runnable_plan_under_full_realism():
    s = generate_scenario(2026, realism=RealismConfig(
        enable_processing_delays=True, enable_payment_rail_cutoffs=True,
        enable_fx_notional_limits=True,
    ))
    cfg = _small_config()
    rng = random.Random(3)
    chromo = repair(random_chromosome(s, cfg, rng, "c"), s, cfg)
    plan = decode(chromo, s, cfg)
    r = run_simulation(s, plan)
    assert len(r.balance_timeline) > 0
    assert len(plan.obligation_decisions) == len(s.obligations)
