import inspect
import json

import scripts.run_agent_pipeline as script
import scripts.run_experiment as existing_script
from src.agents.orchestrator import run_pipeline
from src.data.generator import generate_scenario
from src.data.schemas import GAConfig

SCENARIO = generate_scenario(2026)


def _fast_config(**overrides):
    base = dict(population_size=50, generations=25, elite_count=2, tournament_size=3,
                mutation_rate=0.2, crossover_rate=0.8, random_seed=1,
                parallel_evaluation=False, max_discretionary_actions=10)
    base.update(overrides)
    return GAConfig(**base)


def _fast_fake_qwen_client(system_prompt, user_prompt) -> str:
    """Injected into every run_pipeline() call in this file so these tests never fall
    through to get_default_client() -> a real, ~110s local Ollama call. This file only
    tests JSON-flattening of an already-produced AgentPipelineResult, not the Qwen call
    itself (that is covered by tests/test_explanation_agent.py and
    tests/test_ollama_integration.py)."""

    return json.dumps({"summary_text": "fast fake explanation for pipeline-script tests",
                        "key_findings": [], "recommendation": ""})


# Computed once and reused across tests below -- they all use the identical scenario/
# config, and re-running the (fast but non-trivial) GA per test buys nothing.
_RESULT = run_pipeline(SCENARIO, _fast_config(), llm_client=_fast_fake_qwen_client)


def test_pipeline_result_to_json_is_fully_json_serializable():
    payload = script._pipeline_result_to_json(_RESULT)

    serialized = json.dumps(payload)  # must not raise TypeError on any embedded object
    reloaded = json.loads(serialized)
    assert reloaded["ga_result_headline_metrics"]["feasible"] is True


def test_pipeline_result_to_json_contains_the_required_sections():
    payload = script._pipeline_result_to_json(_RESULT)

    assert set(payload.keys()) == {
        "scenario_brief", "ga_result_headline_metrics", "validation_report", "independent_recheck_matches_ga",
        "escalation_decision", "requires_human_review", "recommendation_report",
    }

    assert "accounts_summary" in payload["scenario_brief"]
    assert "obligations_summary" in payload["scenario_brief"]
    assert "projected_pressure_points" in payload["scenario_brief"]

    assert "best_fitness" in payload["ga_result_headline_metrics"]
    assert "feasible" in payload["ga_result_headline_metrics"]
    assert "metrics" in payload["ga_result_headline_metrics"]

    assert "threshold_breaches" in payload["validation_report"]
    assert "no_op_actions" in payload["validation_report"]
    assert "obligations_met" in payload["validation_report"]
    assert "obligations_unfunded" in payload["validation_report"]
    assert "cumulative_mechanism_flagged" in payload["validation_report"]
    assert "independent_recheck_matches_ga" in payload["validation_report"]


def test_pipeline_result_to_json_headline_metrics_match_the_real_result():
    payload = script._pipeline_result_to_json(_RESULT)

    assert payload["ga_result_headline_metrics"]["best_fitness"] == _RESULT.ga_result.best_fitness_result.fitness
    assert payload["ga_result_headline_metrics"]["feasible"] == _RESULT.ga_result.best_fitness_result.feasible
    assert payload["independent_recheck_matches_ga"] == _RESULT.validation_report.independent_recheck_matches_ga


def test_script_does_not_invent_new_metrics_beyond_existing_result_objects():
    """Every metrics key in the JSON's ga_result_headline_metrics.metrics block must be
    an actual SimulationMetrics field -- nothing extra invented for presentation."""

    from dataclasses import fields

    payload = script._pipeline_result_to_json(_RESULT)

    expected_fields = {f.name for f in fields(_RESULT.ga_result.best_fitness_result.metrics)}
    assert set(payload["ga_result_headline_metrics"]["metrics"].keys()) == expected_fields


def test_script_sources_scenario_and_config_from_the_same_convention_as_run_experiment():
    """Structural check only (no execution of main(), which uses the slow production
    DEFAULT_GA_CONFIG): the script must source scenario/config the same way
    scripts/run_experiment.py does."""

    source = inspect.getsource(script)
    # Both scripts source scenario/config the same way; both now also thread the optional
    # (default all-off) REALISM_CONFIG through generate_scenario, so the demo scenario is
    # unchanged unless a realism flag is flipped in config/simulation_config.py.
    assert "from config.simulation_config import DEFAULT_GA_CONFIG, REALISM_CONFIG, SCENARIO_SEED" in source
    assert "generate_scenario(SCENARIO_SEED, realism=REALISM_CONFIG)" in source
    assert "run_pipeline(scenario, DEFAULT_GA_CONFIG)" in source


def test_results_directory_matches_existing_run_experiment_convention():
    assert script.RESULTS_DIR == existing_script.RESULTS_DIR


def test_script_writes_json_with_indent_and_default_str_matching_house_convention():
    source = inspect.getsource(script)
    assert "json.dump(" in source
    assert "indent=2" in source
    assert "default=str" in source


# --- render_story: 12-section chronological account (presentation only) ------------- #


import dataclasses as _dc

_STORY = script.render_story(_RESULT)
_STORY_FLAT = " ".join(_STORY.split())  # whitespace-normalized: line-wrap-independent


def _section(story: str, i: int) -> str:
    """Text of section i+1 (0-indexed), up to the next section title or end."""
    body = story.split(script._SECTION_TITLES[i], 1)[1]
    nxt = min((body.find(t) for t in script._SECTION_TITLES[i + 1:] if t in body), default=len(body))
    return body[:nxt]


def test_render_story_has_all_twelve_sections_in_order():
    assert len(script._SECTION_TITLES) == 12
    positions = [_STORY.find(t) for t in script._SECTION_TITLES]
    assert all(p != -1 for p in positions), positions
    assert positions == sorted(positions)


def test_render_story_is_deterministic_and_does_not_mutate_the_result():
    before = script._pipeline_result_to_json(_RESULT)
    a, b = script.render_story(_RESULT), script.render_story(_RESULT)
    assert a == b
    assert script._pipeline_result_to_json(_RESULT) == before  # render_story mutated nothing


def test_section2_explains_the_ga_architecture_and_that_fitness_is_not_money():
    s2 = " ".join(_section(_STORY, 1).split())
    # architecture
    for phrase in ("chromosome encodes candidate decisions", "decode(chromosome, scenario, config)",
                   "run_simulation(scenario, plan)", "fitness function", "evolves a population",
                   "selects the single chromosome with the best fitness",
                   "independently decodes + re-simulates"):
        assert phrase in s2
    # fitness described as a ranking score, NOT money -- and never rendered as a dollar amount
    assert "RANKING number, not money and not a dollar cost" in s2
    assert "$-196" not in _STORY and "$196,399" not in _STORY
    assert "best_fitness=" not in _STORY and "threshold_penalties=$" not in _STORY
    # real fitness value present, formatted as a plain number
    fit = _RESULT.ga_result.best_fitness_result.fitness
    assert f"fitness score is {fit:,.2f}" in s2
    # the formula's weights are the ACTUAL constants from fitness.py (copied, not invented)
    from src.optimization import fitness as _fit
    assert f"{_fit.W_CASH_UTILIZATION}*cash_utilization" in _section(_STORY, 1)


def test_section3_lists_exact_ga_decisions_separately_from_exogenous_cash_flows():
    s3 = _section(_STORY, 2)
    tl = _RESULT.validation_report.strategy_timeline
    ga_rows = [r for r in tl if r["source"] == "GA_DECISION"]
    exo_rows = [r for r in tl if r["source"] == "EXOGENOUS"]

    assert "A. GA-selected discretionary actions" in s3
    assert "B. GA-selected obligation release times" in s3
    assert "C. EXOGENOUS scheduled cash flows (not GA decisions)" in s3

    # every GA action appears with its authoritative time+amount, in order
    a_block = s3.split("A. GA-selected", 1)[1].split("B. GA-selected", 1)[0]
    for r in ga_rows:
        assert f"{r['time_hhmm']}  {r['event'].replace('_', ' ')}  ${r['amount']:,.2f}" in a_block

    # every exogenous flow appears in list C with a +/- sign and is NOT in list A/B
    c_block = s3.split("C. EXOGENOUS", 1)[1]
    for r in exo_rows:
        sign = "+" if r["event"] == "CASH_INFLOW" else "-"
        assert f"{r['time_hhmm']}  {sign}${r['amount']:,.2f}" in c_block


def test_section3_obligation_releases_show_id_amount_account_window_and_deadline():
    s3 = _section(_STORY, 2)
    brief = _RESULT.scenario_brief
    ob_lookup = {o["obligation_id"]: o for o in brief.obligations_summary}
    settled = [r for r in _RESULT.validation_report.strategy_timeline
               if r["event"] == "OBLIGATION_SETTLED"]
    assert settled
    b_block = s3.split("B. GA-selected obligation release times", 1)[1].split("C. EXOGENOUS", 1)[0]
    for r in settled:
        ob = ob_lookup[r["obligation_id"]]
        assert r["obligation_id"] in b_block
        assert f"${r['amount']:,.2f}" in b_block
        assert f"by {r['account_id']}" in b_block
        assert f"release {r['time_hhmm']}" in b_block
        assert f"deadline {script._hhmm(ob['deadline'])}" in b_block


def test_section4_is_chronological_and_labels_each_fact_by_type():
    s4 = _section(_STORY, 3)
    heads = [ln for ln in s4.splitlines() if ln.startswith("[") and "]  FACT - " in ln]
    tl = _RESULT.validation_report.strategy_timeline
    assert 0 < len(heads) <= len(tl)
    times = [h[1:6] for h in heads]
    assert times == sorted(times)                       # chronological
    assert times[0] == tl[0]["time_hhmm"]
    real_times = {r["time_hhmm"] for r in tl}
    assert all(t in real_times for t in times)          # no fabricated timestamps
    for label in ("FACT - GA DECISION", "FACT - EXOGENOUS EVENT", "FACT - OBLIGATION",
                  "FACT - SIMULATOR CONSEQUENCE"):
        assert label in s4
    # GA decisions never claim a recorded reason
    assert "Rationale:      not recorded -- the optimizer does not store why the GA chose this" in s4


def test_section4_on_time_flag_matches_the_authoritative_row():
    s4 = _section(_STORY, 3)
    for r in _RESULT.validation_report.strategy_timeline:
        if r["event"] == "OBLIGATION_SETTLED":
            expected = "ON TIME" if r.get("on_time") else "LATE"
            assert f"{r['obligation_id']} released" in s4
            # the window line for that obligation ends with the expected on-time verdict
            block = s4.split(f"{r['obligation_id']} released", 1)[1]
            assert expected in block.split("[", 1)[0]


def test_section4_collapse_never_hides_a_penalty():
    """Every penalty tick must be visible -- either as its own block or, when identical
    consecutive rows are collapsed, in a note that still states the per-tick amount."""

    s4 = _section(_STORY, 3)
    tl = _RESULT.validation_report.strategy_timeline
    pen_rows = [r for r in tl if r["event"] == "PENALTY_APPLIED" and r.get("penalty") is not None]
    assert pen_rows
    for r in pen_rows:
        assert f"penalty of ${r['penalty']:,.2f}" in s4
    if "consecutive ticks" in s4:  # a collapse happened -> it must carry an amount + span
        for note in [ln for ln in s4.splitlines() if "consecutive ticks" in ln]:
            assert "$" in note and ".." in note


def test_section5_shows_the_threshold_breach_mechanical_chain():
    tl = _RESULT.validation_report.strategy_timeline
    breach = next((r for r in tl if r["event"] == "THRESHOLD_BREACH"), None)
    s5 = _section(_STORY, 4)
    s5_flat = " ".join(s5.split())
    if breach is None:
        assert "No account crossed its minimum cash threshold" in s5
        return
    # balance before -> (obligation payment) -> balance after -> threshold -> shortfall -> penalty
    assert "the mechanical chain:" in s5
    assert f"balance before payment    : ${breach['balance_before']:,.2f}" in s5
    assert f"balance after payment     : ${breach['balance_after']:,.2f}" in s5
    assert f"minimum threshold         : ${breach['min_threshold']:,.2f}" in s5
    assert f"shortfall below threshold : ${breach['shortfall']:,.2f}" in s5
    bsum = next(b for b in _RESULT.validation_report.threshold_breaches
                if b["account_id"] == breach["account_id"])
    assert f"${bsum['total_penalty']:,.2f} in total" in s5
    # inference is explicitly labelled, and missing rationale is not fabricated
    assert "INTERPRETATION:" in s5
    assert "the optimizer does not record the GA's rationale" in s5_flat


def test_section6_explains_feasibility_from_authoritative_facts():
    vr = _RESULT.validation_report
    s6 = " ".join(_section(_STORY, 5).split())
    assert f"{len(vr.obligations_met)} of {len(vr.obligations_met) + len(vr.obligations_unfunded)} obligations reached SETTLED" in s6
    assert f"{len(vr.obligations_unfunded)} obligations were unfunded" in s6
    assert f"{vr.hard_constraint_violations} hard constraint violation(s)" in s6
    assert "SOFT economic penalties" in s6
    assert f"independent_recheck_matches_ga={vr.independent_recheck_matches_ga}" in s6


def test_section8_frames_the_penalty_as_a_trade_off_with_labelled_interpretation():
    m = _RESULT.ga_result.best_fitness_result.metrics
    vr = _RESULT.validation_report
    s8 = _section(_STORY, 7)
    s8_flat = " ".join(s8.split())
    if vr.threshold_breaches:
        assert "THE TRADE-OFF:" in s8
        assert f"${m.threshold_penalties:,.2f}" in s8
        for b in vr.threshold_breaches:
            assert f"${b['total_penalty']:,.2f}" in s8
        assert "INTERPRETATION:" in s8
        assert "does not record whether such an alternative was evaluated" in s8_flat
        # never claims the GA "chose" the penalty over a specific rejected alternative
        assert "we cannot say the GA 'chose' the penalty over that alternative" in s8_flat


def test_section9_separates_what_we_know_from_what_we_do_not_know():
    s9 = _section(_STORY, 8)
    assert "WE KNOW" in s9 and "WE DO NOT KNOW" in s9
    know = s9.split("WE KNOW", 1)[1].split("WE DO NOT KNOW", 1)[0]
    dont = s9.split("WE DO NOT KNOW", 1)[1]
    assert "exact discretionary actions the GA selected" in know
    assert "end-of-tick account balances" in know
    for missing in ("WHY the GA chose each action", "alternatives the GA considered and rejected",
                    "population of candidate chromosomes", "per-event intra-tick balances",
                    "applied FX rate"):
        assert missing in dont
    assert "the optimizer does not currently record any of this" in s9


def test_section10_11_keep_the_agent_role_distinction_and_qwen_trust_fields():
    rec = _RESULT.recommendation_report
    s10 = " ".join(_section(_STORY, 9).split())
    s11 = _section(_STORY, 10)
    assert "NOT a second optimizer" in s10
    assert "Optimization Agent      = searches for and decides the strategy." in _section(_STORY, 9)
    assert "Validation & Risk Agent = independently checks that strategy" in _section(_STORY, 9)
    assert "Qwen computes nothing about the optimization." in s11
    for forbidden in ("recalculate\nmetrics".replace("\n", " "), "invent values", "invent actions",
                      "invent evidence IDs", "change the GA\nresult".replace("\n", " "),
                      "override the Validation"):
        assert forbidden in " ".join(s11.split())
    # trust fields surfaced verbatim, not altered
    assert f"verified = {rec.verified}" in s11
    assert f"grounding_passed = {rec.grounding_passed}" in s11


def test_section12_final_verdict_has_the_six_labelled_lines():
    s12 = _section(_STORY, 11)
    for label in ("Problem:", "Winning strategy:", "Outcome:", "Remaining risk:",
                  "Validation:", "Trust status:"):
        assert label in s12


def test_render_story_handles_unavailable_qwen_without_fabricating():
    from src.agents.contracts import RecommendationReport

    down = _dc.replace(
        _RESULT,
        recommendation_report=RecommendationReport(
            summary_text="", available=False, verified=False,
            failure_reason="OllamaUnavailableError: simulated",
        ),
    )
    story = script.render_story(down)
    flat = " ".join(story.split())
    assert "Qwen output unavailable: OllamaUnavailableError: simulated" in flat
    assert all(t in story for t in script._SECTION_TITLES)          # all 12 sections still render
    assert "genetic algorithm" in flat and "NOT a second optimizer" in flat
    # no fabricated Qwen prose
    assert "verified = " not in flat  # the verified line is only printed when Qwen is available


def test_render_story_authoritative_numbers_are_copied_not_recomputed():
    """Spot-check: the amounts in the walkthrough equal the strategy_timeline rows exactly,
    and section 8's penalty equals the validation breach summary exactly."""

    tl = _RESULT.validation_report.strategy_timeline
    story = _STORY
    checked = 0
    for r in tl:
        if r["source"] == "GA_DECISION" and r.get("executed") and r.get("amount") is not None:
            assert f"${r['amount']:,.2f}" in story
            checked += 1
        if r["event"] == "PENALTY_APPLIED" and r.get("penalty") is not None:
            assert f"${r['penalty']:,.2f}" in story
            checked += 1
    assert checked > 0
    for b in _RESULT.validation_report.threshold_breaches:
        assert f"${b['total_penalty']:,.2f}" in story
        assert f"${b['total_shortfall']:,.2f}" in story


def test_render_story_does_not_change_optimization_or_validation_outputs():
    """render_story is downstream, read-only presentation: the GA/validation numbers on
    the pipeline result are identical before and after rendering."""

    fit_before = _RESULT.ga_result.best_fitness_result.fitness
    feasible_before = _RESULT.validation_report.feasible
    tl_before = _RESULT.validation_report.strategy_timeline
    script.render_story(_RESULT)
    assert _RESULT.ga_result.best_fitness_result.fitness == fit_before
    assert _RESULT.validation_report.feasible == feasible_before
    assert _RESULT.validation_report.strategy_timeline == tl_before
