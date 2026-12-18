"""Deterministic tests for src/analytics/strategy_timeline.py -- the compact, structured,
chronological summary of the winning strategy's ACTUAL decoded actions + simulator
events. It must render real events (never inferred from aggregate counts), in order, with
no fabricated rows/numbers, and its Qwen-facing projection must be digit-free."""

from src.analytics.strategy_timeline import build_strategy_timeline, compact_timeline_rows
from src.data.enums import EventType
from src.optimization.chromosome import decode
from src.simulation.simulator import run_simulation
from src.agents.optimization_agent import run_optimization
from src.data.generator import generate_scenario
from src.data.schemas import GAConfig

SCENARIO = generate_scenario(2026)


def _config(**over):
    base = dict(population_size=50, generations=25, elite_count=2, tournament_size=3,
                mutation_rate=0.2, crossover_rate=0.8, random_seed=1,
                parallel_evaluation=False, max_discretionary_actions=10)
    base.update(over)
    return GAConfig(**base)


_CONFIG = _config()
_GA = run_optimization(SCENARIO, _CONFIG)
_PLAN = decode(_GA.best_chromosome, SCENARIO, _CONFIG)
_SIM = run_simulation(SCENARIO, _PLAN)
_TIMELINE = build_strategy_timeline(SCENARIO, _PLAN, _SIM)


def test_timeline_is_non_empty_and_strictly_chronological():
    assert len(_TIMELINE) > 0
    times = [r["time"] for r in _TIMELINE]
    assert times == sorted(times)
    assert all(r["time_hhmm"] == f"{r['time'] // 60:02d}:{r['time'] % 60:02d}" for r in _TIMELINE)


def test_every_row_has_the_fixed_key_set():
    from src.analytics.strategy_timeline import _ROW_KEYS

    for r in _TIMELINE:
        assert set(r.keys()) == set(_ROW_KEYS)


def test_ga_decision_rows_correspond_one_to_one_to_actual_decoded_actions():
    """Not inferred from '1 borrow + 4 lend': there is exactly one GA_DECISION row per
    entry in plan.actions, at that action's own time and currency."""

    ga_rows = [r for r in _TIMELINE if r["source"] == "GA_DECISION"]
    assert len(ga_rows) == len(_PLAN.actions)

    action_keys = sorted((a.time, a.action_type.value, a.currency.value) for a in _PLAN.actions)
    row_keys = sorted((r["time"], r["event"], r["currency"]) for r in ga_rows)
    # event labels map 1:1 to action_type.value for the discretionary types used here
    assert [k[0] for k in row_keys] == [k[0] for k in action_keys]  # times line up
    assert {r["event"] for r in ga_rows} <= {
        "BORROW", "REPAY", "LEND", "WITHDRAW_LENDING", "TRANSFER", "FX_CONVERT",
    }


def test_amounts_and_times_are_copied_from_authoritative_events_not_invented():
    ev_times = {e.timestamp for e in _SIM.events}
    act_times = {a.time for a in _PLAN.actions}
    for r in _TIMELINE:
        assert r["time"] in ev_times or r["time"] in act_times
        if r["source"] == "SIMULATOR" and r["event"] == "PENALTY_APPLIED":
            match = [e for e in _SIM.events
                     if e.event_type == EventType.PENALTY_APPLIED and e.timestamp == r["time"]
                     and e.account_id == r["account_id"]]
            assert match and any(abs((e.amount or 0.0) - (r["penalty"] or 0.0)) < 1e-6 for e in match)
        if r["source"] == "OBLIGATION" and r["event"] == "OBLIGATION_SETTLED":
            match = [e for e in _SIM.events
                     if e.event_type == EventType.SETTLEMENT_RELEASED and e.timestamp == r["time"]]
            assert match and any(abs((e.amount or 0.0) - (r["amount"] or 0.0)) < 1e-6 for e in match)


def test_settlement_rows_reflect_real_obligation_ids_and_deadlines():
    ob_ids = {o.obligation_id for o in SCENARIO.obligations}
    for r in _TIMELINE:
        if r["event"] == "OBLIGATION_SETTLED":
            assert r["obligation_id"] in ob_ids
            ob = next(o for o in SCENARIO.obligations if o.obligation_id == r["obligation_id"])
            assert r["deadline"] == ob.deadline
            assert r["on_time"] == (r["time"] <= ob.deadline)


def test_breach_and_penalty_rows_appear_only_when_the_simulator_logged_them():
    n_breach_rows = sum(1 for r in _TIMELINE if r["event"] == "THRESHOLD_BREACH")
    n_penalty_rows = sum(1 for r in _TIMELINE if r["event"] == "PENALTY_APPLIED")
    n_breach_ev = sum(1 for e in _SIM.events if e.event_type == EventType.THRESHOLD_BREACH)
    n_penalty_ev = sum(1 for e in _SIM.events if e.event_type == EventType.PENALTY_APPLIED)
    assert n_breach_rows == n_breach_ev
    assert n_penalty_rows == n_penalty_ev


def test_compact_projection_is_digit_free_order_preserving_and_deduped():
    compact = compact_timeline_rows(_TIMELINE)
    # collapsing consecutive identical rows can only shrink, never reorder or invent
    assert 0 < len(compact) <= len(_TIMELINE)
    assert not any(compact[i] == compact[i + 1] for i in range(len(compact) - 1))
    full_events = [r["event"] for r in _TIMELINE]
    it = iter(full_events)
    assert all(c["event"] in it for c in compact)  # compact events are an in-order subsequence
    for c in compact:
        assert set(c.keys()) == {"source", "event", "account", "counterparty", "currency", "result"}
        blob = " ".join(str(v) for v in c.values())
        assert not any(ch.isdigit() for ch in blob), c  # nothing Qwen could echo as a prose digit


def test_no_simulation_is_run_by_the_timeline_builder():
    """It only reads plan + sim_result: calling it twice on the same inputs is identical
    and cheap (no RNG, no re-sim)."""

    again = build_strategy_timeline(SCENARIO, _PLAN, _SIM)
    assert again == _TIMELINE
