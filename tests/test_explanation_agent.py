import inspect
import json
import math

from src.agents import explanation_agent, llm_client
from src.agents.contracts import RecommendationReport, ValidationReport
from src.agents.optimization_agent import run_optimization
from src.agents.scenario_liquidity_agent import build_scenario_brief
from src.agents.validation_risk_agent import validate
from src.data.generator import generate_scenario
from src.data.schemas import GAConfig

SCENARIO = generate_scenario(2026)


def _fast_config(**overrides):
    base = dict(population_size=50, generations=25, elite_count=2, tournament_size=3,
                mutation_rate=0.2, crossover_rate=0.8, random_seed=1,
                parallel_evaluation=False, max_discretionary_actions=10)
    base.update(overrides)
    return GAConfig(**base)


def _real_upstream(config):
    """Runs the real (fast) GA + validation once, reused across several tests so we
    don't pay for a fresh GA run per test."""
    ga_result = run_optimization(SCENARIO, config)
    validation_report = validate(SCENARIO, config, ga_result)
    scenario_brief = build_scenario_brief(SCENARIO)
    return ga_result, validation_report, scenario_brief


_CONFIG = _fast_config()
_GA_RESULT, _VALIDATION_REPORT, _SCENARIO_BRIEF = _real_upstream(_CONFIG)


def _valid_json_response(**overrides):
    payload = {
        "summary": "The optimizer found a feasible strategy funding all obligations.",
        "key_findings": ["All obligations were met.", "No hard constraint violations were found."],
        "risk_notes": ["Some soft threshold-penalty exposure remains."],
        "recommendation": "Proceed with this strategy.",
    }
    payload.update(overrides)
    return json.dumps(payload)


# --- 1/2: context and prompt construction -------------------------------------------- #


def test_context_construction_separates_outcome_facts_and_breach_facts():
    """Compact narrator context (Phase 6b): outcome vs. fact table vs. breach facts are
    distinct sections; the supplied narrative bullets are DELIBERATELY not carried."""

    context = explanation_agent._build_explanation_context(
        _SCENARIO_BRIEF, _GA_RESULT, _VALIDATION_REPORT, ["strategy bullet"], ["timeline bullet"],
    )
    assert set(context) == {"scenario", "outcome", "facts", "breach_facts", "risk_flags",
                            "strategy_timeline", "notes"}
    assert context["outcome"]["feasible"] == _VALIDATION_REPORT.feasible
    assert context["outcome"]["hard_constraint_violations"] == _VALIDATION_REPORT.hard_constraint_violations
    assert "total_lending_income" in context["facts"]
    assert all(k.startswith("breach.") for k in context["breach_facts"])
    # narrative bullets must NOT appear anywhere in the context
    blob = json.dumps(context)
    assert "strategy bullet" not in blob and "timeline bullet" not in blob


def test_qwen_receives_only_compact_plain_facts_no_scenario_chromosome_or_timeline():
    context = explanation_agent._build_explanation_context(_SCENARIO_BRIEF, _GA_RESULT, _VALIDATION_REPORT)
    prompt = explanation_agent._build_user_prompt(context)

    # Sectioned plain-text prompt, no giant JSON blob.
    for section in ("SCENARIO", "OUTCOME", "FACT TABLE", "BREACH FACTS", "RISK FLAGS", "NOTES", "OUTPUT"):
        assert section in prompt

    # No live-object reprs, no raw account/obligation structures, no action timeline.
    assert "MarketScenario(" not in prompt
    assert "Chromosome(" not in prompt
    assert "ActionGene(" not in prompt
    assert repr(SCENARIO)[:40] not in prompt
    assert repr(_GA_RESULT.best_chromosome)[:20] not in prompt
    assert "[GA DECISION]" not in prompt and "[NO-OP / INVALID]" not in prompt
    assert "opening_balance" not in prompt and "hard_cutoff" not in prompt

    # _build_user_prompt still raises loudly if a live object leaks into the context.
    import pytest as _pytest
    with _pytest.raises(TypeError):
        explanation_agent._build_user_prompt({"scenario": {"x": object()}})


def test_explain_passes_only_the_built_prompts_to_the_client_not_live_objects():
    captured = {}

    def capturing_client(system_prompt, user_prompt):
        captured["system"] = system_prompt
        captured["user"] = user_prompt
        return _valid_json_response()

    explanation_agent.explain(SCENARIO, _CONFIG, _GA_RESULT, _VALIDATION_REPORT, _SCENARIO_BRIEF, client=capturing_client)

    assert isinstance(captured["system"], str)
    assert isinstance(captured["user"], str)
    assert "MarketScenario(" not in captured["user"]
    assert "Chromosome(" not in captured["user"]


# --- 3/4: call count and happy path ---------------------------------------------------- #


def test_qwen_is_called_exactly_once_per_explanation_request():
    call_count = {"n": 0}

    def counting_client(system_prompt, user_prompt):
        call_count["n"] += 1
        return _valid_json_response()

    explanation_agent.explain(SCENARIO, _CONFIG, _GA_RESULT, _VALIDATION_REPORT, _SCENARIO_BRIEF, client=counting_client)

    assert call_count["n"] == 1


def test_a_mocked_valid_response_produces_a_recommendation_report():
    report = explanation_agent.explain(
        SCENARIO, _CONFIG, _GA_RESULT, _VALIDATION_REPORT, _SCENARIO_BRIEF,
        client=lambda s, u: _valid_json_response(),
    )

    assert isinstance(report, RecommendationReport)
    assert report.available is True
    assert report.summary_text.startswith("The optimizer found")
    assert len(report.key_findings) >= 2
    assert report.recommendation == "Proceed with this strategy."
    assert report.failure_reason == ""


# --- 5/6/7: grounding -------------------------------------------------------------------- #


def test_grounding_accepts_a_number_present_in_the_deterministic_facts():
    real_fitness = _GA_RESULT.best_fitness_result.fitness
    text = f"The best fitness achieved was {real_fitness:.2f}."
    context = explanation_agent._build_explanation_context(_SCENARIO_BRIEF, _GA_RESULT, _VALIDATION_REPORT, [], [])

    passed, unsupported = explanation_agent.ground_text(text, context)

    assert passed is True
    assert unsupported == ()


def test_grounding_flags_a_fabricated_number():
    context = explanation_agent._build_explanation_context(_SCENARIO_BRIEF, _GA_RESULT, _VALIDATION_REPORT, [], [])
    text = "The strategy earned $47,382,910.55 in lending income, a record result."

    passed, unsupported = explanation_agent.ground_text(text, context)

    assert passed is False
    assert "$47,382,910.55" in unsupported


def test_grounding_flags_an_unsupported_percentage_claim():
    context = explanation_agent._build_explanation_context(_SCENARIO_BRIEF, _GA_RESULT, _VALIDATION_REPORT, [], [])
    text = "Cash utilization reached an implausible 250% this run."

    passed, unsupported = explanation_agent.ground_text(text, context)

    assert passed is False
    assert any("250" in u for u in unsupported)


def test_grounding_accepts_a_percentage_matching_a_real_ratio_fact():
    """Complements the failure-case percentage test above: a percentage phrasing of a
    real ratio fact (cash_utilization is stored as a 0-1 ratio, e.g. 0.9948) must still
    ground successfully when phrased as a percentage (e.g. "99.48%")."""

    cash_utilization = _GA_RESULT.best_fitness_result.metrics.cash_utilization
    context = explanation_agent._build_explanation_context(_SCENARIO_BRIEF, _GA_RESULT, _VALIDATION_REPORT, [], [])
    text = f"Cash utilization reached {cash_utilization * 100:.2f}% this run."

    passed, unsupported = explanation_agent.ground_text(text, context)

    assert passed is True
    assert unsupported == ()


# --- collection-count grounding (deterministic derived facts) ------------------------ #


def test_grounding_accepts_a_collection_count_derived_from_obligations_met():
    """The real qwen3:8b run that motivated this change produced 'All 5 obligations
    were fulfilled...' -- this must ground successfully because len(obligations_met)
    == 5 is a deterministic, structural fact about the supplied ValidationReport, even
    though no scalar "5" fact was ever placed directly in the context."""

    assert len(_VALIDATION_REPORT.obligations_met) == 5  # the exact real-world case
    context = explanation_agent._build_explanation_context(_SCENARIO_BRIEF, _GA_RESULT, _VALIDATION_REPORT, [], [])
    text = "All 5 obligations were fulfilled within their allowed windows."

    passed, unsupported = explanation_agent.ground_text(text, context)

    assert passed is True
    assert unsupported == ()


def test_grounding_rejects_a_fabricated_count_not_matching_any_collection_length():
    # A deliberately implausible count, far outside the range of any real collection
    # length OR dollar/ratio fact in this fixture, so it cannot coincidentally collide
    # with an unrelated real fact within the grounding tolerance.
    context = explanation_agent._build_explanation_context(_SCENARIO_BRIEF, _GA_RESULT, _VALIDATION_REPORT, [], [])
    text = "A total of 123456789 obligations were reviewed during this run."

    passed, unsupported = explanation_agent.ground_text(text, context)

    assert passed is False
    assert "123456789" in unsupported


def test_grounding_does_not_infer_arithmetic_combinations_of_facts():
    """Guards against over-generalizing collection-count grounding into an arithmetic
    inference engine: the sum of obligations_met and obligations_unfunded counts must
    NOT be treated as an automatically-groundable fact just because each addend is."""

    total = len(_VALIDATION_REPORT.obligations_met) + len(_VALIDATION_REPORT.obligations_unfunded)
    # Pick a total that is deliberately NOT itself a real fact/collection length anywhere
    # in the context (obligations_met=5, obligations_unfunded=0 in the real fixture, so
    # their sum equals 5 and would coincidentally collide -- use a clearly fabricated,
    # unrelated value instead to keep this test meaningful regardless of fixture data).
    fabricated_unrelated_total = 4321
    context = explanation_agent._build_explanation_context(_SCENARIO_BRIEF, _GA_RESULT, _VALIDATION_REPORT, [], [])
    text = f"A combined total of {fabricated_unrelated_total} obligation records were processed."

    passed, unsupported = explanation_agent.ground_text(text, context)

    assert passed is False
    assert str(fabricated_unrelated_total) in unsupported
    assert total >= 0  # sanity: the addends themselves are real, unrelated facts


def test_grounding_still_accepts_the_real_best_fitness_value():
    """Regression guard: the collection-count extension must not affect the existing
    scalar-fact grounding path."""

    real_fitness = _GA_RESULT.best_fitness_result.fitness
    context = explanation_agent._build_explanation_context(_SCENARIO_BRIEF, _GA_RESULT, _VALIDATION_REPORT, [], [])
    text = f"The optimizer achieved a best fitness of {real_fitness:.2f}."

    passed, unsupported = explanation_agent.ground_text(text, context)

    assert passed is True
    assert unsupported == ()


def test_grounding_accepts_total_penalty_directly_but_rejects_a_derived_per_tick_split():
    """Regression test for a real qwen3:8b failure mode: Qwen inferred a "per-breach"
    penalty by dividing total_penalty by breach_tick_count (420,054.12 / 2 ==
    210,027.06). total_penalty is an account-level total across all its breach ticks
    combined (see src/analytics/breach_analysis.py::ThresholdBreachSummary), NOT a
    per-tick amount -- individual ticks can have different shortfalls and therefore
    different penalties, so this division is an unsupported inference, not a real fact,
    and must keep failing grounding even after the total_penalty fact was added."""

    breach_report = ValidationReport(
        feasible=True, hard_constraint_violations=0,
        obligations_met=("ob_a",), obligations_unfunded=(),
        threshold_breaches=(
            {"account_id": "acc_a_usd", "currency": "USD", "total_shortfall": 84010823.96456684,
             "breach_tick_count": 2, "first_breach_time": 774, "last_breach_time": 780,
             "total_penalty": 420054.1198228342},
        ),
    )
    context = explanation_agent._build_explanation_context(_SCENARIO_BRIEF, _GA_RESULT, breach_report, [], [])

    direct_text = "The USD account acc_a_usd incurred a total threshold penalty of $420,054.12."
    passed, unsupported = explanation_agent.ground_text(direct_text, context)
    assert passed is True
    assert unsupported == ()

    derived_text = "The USD account acc_a_usd breached its threshold, resulting in a total penalty of $210,027.06."
    passed, unsupported = explanation_agent.ground_text(derived_text, context)
    assert passed is False
    assert "$210,027.06" in unsupported


def test_grounding_still_rejects_a_fabricated_monetary_value():
    """Regression guard: the collection-count extension must not weaken rejection of an
    unrelated, fabricated monetary figure."""

    context = explanation_agent._build_explanation_context(_SCENARIO_BRIEF, _GA_RESULT, _VALIDATION_REPORT, [], [])
    text = "The strategy generated an extraordinary $73,555,201.19 in net profit."

    passed, unsupported = explanation_agent.ground_text(text, context)

    assert passed is False
    assert "$73,555,201.19" in unsupported


def test_a_response_with_fabricated_numbers_marks_grounding_failed_but_stays_available():
    report = explanation_agent.explain(
        SCENARIO, _CONFIG, _GA_RESULT, _VALIDATION_REPORT, _SCENARIO_BRIEF,
        client=lambda s, u: _valid_json_response(summary="We earned $88,123,456.00 in profit."),
    )

    assert report.available is True  # a parseable response was received
    assert report.grounding_passed is False
    assert len(report.unsupported_claims) > 0


def test_grounding_backstop_reconciles_with_a_verified_claim_on_a_signed_fact():
    """Known pre-existing quirk, fixed: Qwen states a negative fact's MAGNITUDE without
    its accounting sign ("net financing INCOME of $X" for net_financing_cost = -X) and
    attaches a correctly-signed claim. verify_claims Gate 3 (sign-aware) passes it, so
    the secondary ground_text backstop must not still flag that same number."""

    nfc = _GA_RESULT.best_fitness_result.metrics.net_financing_cost
    assert nfc < 0  # the fixture's net_financing_cost really is negative
    sentence = f"Net financing was a net income of ${abs(nfc):,.0f}."
    resp = json.dumps({
        "summary_text": sentence, "key_findings": [], "risk_notes": [], "recommendation": "",
        "claims": [{"text": sentence, "fact_ids": ["net_financing_cost"], "value": nfc,
                    "unit": "currency", "currency": None, "scale": "absolute"}],
    })
    report = explanation_agent.explain(
        SCENARIO, _CONFIG, _GA_RESULT, _VALIDATION_REPORT, _SCENARIO_BRIEF, client=lambda s, u: resp,
    )
    assert report.available is True
    assert report.verified is True and report.verification_failures == ()
    assert report.grounding_passed is True          # the reconciliation
    assert report.unsupported_claims == ()

    # ...but a fabricated number that NO passing claim vouches for is still flagged.
    bad = _valid_json_response(summary="We also quietly booked $88,123,456.00 of hidden profit.")
    r2 = explanation_agent.explain(SCENARIO, _CONFIG, _GA_RESULT, _VALIDATION_REPORT, _SCENARIO_BRIEF,
                                   client=lambda s, u: bad)
    assert r2.grounding_passed is False and r2.unsupported_claims != ()


def test_verify_claims_exposes_covered_values_only_for_passing_claims():
    fact_table = explanation_agent._build_fact_table(_GA_RESULT.best_fitness_result, _VALIDATION_REPORT)
    income = fact_table["total_lending_income"]["value"]

    ok = explanation_agent.verify_claims(
        [{"text": f"income ${income:,.2f}", "fact_ids": ["total_lending_income"], "value": income,
          "unit": "currency", "currency": None, "scale": "absolute"}],
        f"income ${income:,.2f}", fact_table)
    assert ok.verified is True
    assert any(math.isclose(income, c) for c in ok.covered_values)

    # a claim that fails Gate 3 contributes NOTHING to covered_values
    bad = explanation_agent.verify_claims(
        [{"text": "x $999,999.00", "fact_ids": ["total_lending_income"], "value": 999999.0,
          "unit": "currency", "currency": None, "scale": "absolute"}],
        "x $999,999.00", fact_table)
    assert bad.verified is False
    assert not any(math.isclose(999999.0, c) for c in bad.covered_values)


# --- 8: malformed output ------------------------------------------------------------------ #


def test_malformed_qwen_output_is_handled_safely():
    report = explanation_agent.explain(
        SCENARIO, _CONFIG, _GA_RESULT, _VALIDATION_REPORT, _SCENARIO_BRIEF,
        client=lambda s, u: "not json and no SUMMARY header, just prose text.",
    )

    assert report.available is False
    assert "malformed" in report.failure_reason.lower()
    assert report.summary_text == ""


def test_client_exception_is_handled_safely_and_does_not_propagate():
    def crashing_client(system_prompt, user_prompt):
        raise TimeoutError("upstream timed out")

    report = explanation_agent.explain(
        SCENARIO, _CONFIG, _GA_RESULT, _VALIDATION_REPORT, _SCENARIO_BRIEF, client=crashing_client,
    )

    assert report.available is False
    assert "TimeoutError" in report.failure_reason


def test_default_client_unreachable_ollama_fails_safely_without_a_real_network_call():
    """Simulates the local Ollama service being unreachable by monkeypatching
    llm_client's internal implementation function -- this exercises the DEFAULT
    (uninjected) client path via get_default_client() without making any real network
    call, keeping this test independent of whether Ollama is actually installed/running
    on the machine executing the suite."""

    real_impl = llm_client._ollama_qwen_client

    def fake_unreachable(system_prompt, user_prompt):
        raise llm_client.OllamaUnavailableError("simulated: Ollama not reachable")

    llm_client._ollama_qwen_client = fake_unreachable
    try:
        report = explanation_agent.explain(SCENARIO, _CONFIG, _GA_RESULT, _VALIDATION_REPORT, _SCENARIO_BRIEF)
    finally:
        llm_client._ollama_qwen_client = real_impl

    assert report.available is False
    assert "OllamaUnavailableError" in report.failure_reason


# --- 9/10: failure does not alter ValidationReport/GAResult --------------------------------- #


def test_qwen_failure_does_not_alter_validation_report():
    before = _VALIDATION_REPORT
    explanation_agent.explain(
        SCENARIO, _CONFIG, _GA_RESULT, _VALIDATION_REPORT, _SCENARIO_BRIEF,
        client=lambda s, u: (_ for _ in ()).throw(TimeoutError("boom")),
    )
    assert _VALIDATION_REPORT == before
    assert _VALIDATION_REPORT.feasible is True
    assert _VALIDATION_REPORT.hard_constraint_violations == 0


def test_qwen_failure_does_not_alter_ga_result():
    fitness_before = _GA_RESULT.best_fitness_result.fitness
    chromosome_before = _GA_RESULT.best_chromosome
    explanation_agent.explain(
        SCENARIO, _CONFIG, _GA_RESULT, _VALIDATION_REPORT, _SCENARIO_BRIEF,
        client=lambda s, u: "malformed, no headers",
    )
    assert _GA_RESULT.best_fitness_result.fitness == fitness_before
    assert _GA_RESULT.best_chromosome is chromosome_before


# --- 11: hard vs soft constraint language -------------------------------------------------- #


def test_hard_vs_soft_constraint_distinction_is_preserved_in_context_and_output():
    context = explanation_agent._build_explanation_context(_SCENARIO_BRIEF, _GA_RESULT, _VALIDATION_REPORT, [], [])
    assert "hard_constraint_violations == 0" in context["notes"]["feasibility"]
    assert "soft cost" in context["notes"]["breaches_are_soft"].lower()

    report = explanation_agent.explain(
        SCENARIO, _CONFIG, _GA_RESULT, _VALIDATION_REPORT, _SCENARIO_BRIEF,
        client=lambda s, u: _valid_json_response(),
    )
    # explain() must never reinterpret ValidationReport.feasible -- it is not even a
    # field explain() writes to; this asserts the ORIGINAL report object is untouched.
    assert _VALIDATION_REPORT.feasible is True


def test_system_prompt_instructs_qwen_to_separate_hard_and_soft_constraints():
    assert "hard constraint" in explanation_agent.SYSTEM_PROMPT.lower()
    assert "soft" in explanation_agent.SYSTEM_PROMPT.lower()
    assert "do not invent" in explanation_agent.SYSTEM_PROMPT.lower()
    assert "do not" in explanation_agent.SYSTEM_PROMPT.lower()


# --- 12: empty / no-breach validation reports ------------------------------------------------ #


def test_empty_validation_report_is_handled_without_error():
    empty_report = ValidationReport(
        feasible=True, hard_constraint_violations=0,
        obligations_met=("ob_a",), obligations_unfunded=(),
        threshold_breaches=(), cumulative_mechanism_flagged=(), no_op_actions=(),
    )
    report = explanation_agent.explain(
        SCENARIO, _CONFIG, _GA_RESULT, empty_report, _SCENARIO_BRIEF,
        client=lambda s, u: _valid_json_response(),
    )
    assert report.available is True


# --- 13: narrative prose / action timeline NOT forwarded to Qwen (Phase 6b) --------- #


def test_explain_does_not_rebuild_or_forward_the_action_timeline():
    """Phase 6b: the detailed action timeline / narrative prose caused qwen3:8b to
    fabricate event ids, and is redundant with the structured facts. explain() must no
    longer import or run the narrative builders (nor the 3rd decode/simulate pass)."""

    assert not hasattr(explanation_agent, "build_timeline_narrative")
    assert not hasattr(explanation_agent, "build_strategy_summary")
    assert not hasattr(explanation_agent, "run_simulation")
    src = inspect.getsource(explanation_agent)
    assert "build_timeline_narrative" not in src
    assert "run_simulation(" not in src


def test_narrative_bullets_passed_positionally_are_not_forwarded_to_qwen():
    plan_bullets = ["a narrative bullet that must NOT reach the model"]
    context = explanation_agent._build_explanation_context(
        _SCENARIO_BRIEF, _GA_RESULT, _VALIDATION_REPORT, plan_bullets, ["t"],
    )
    prompt = explanation_agent._build_user_prompt(context)
    assert "a narrative bullet that must NOT reach the model" not in prompt
    assert "grounded_strategy_narrative" not in context


# --- 14: no live external provider referenced -------------------------------------------------- #


def test_no_external_llm_provider_is_referenced_anywhere_in_the_agent_layer():
    forbidden = ("openai", "anthropic", "claude", "gemini", "cohere", "bedrock")
    for module in (explanation_agent, llm_client):
        source = inspect.getsource(module).lower()
        for term in forbidden:
            assert term not in source, f"{module.__name__} unexpectedly references '{term}'"


def test_llm_client_is_the_only_module_with_the_qwen_client_factory():
    assert hasattr(llm_client, "get_default_client")
    assert not hasattr(explanation_agent, "_unconfigured_client")


# --- metric_facts: stable fact_id, value, unit, meaning for every headline metric ---- #


def test_metric_facts_expose_stable_fact_id_value_unit_and_meaning():
    """Contract evolved (Phase 5): each metric_facts entry now carries a typed
    unit_kind + currency + scale alongside value/meaning, so a claim can be checked for
    unit and scale, not just numeric equality."""

    context = explanation_agent._build_explanation_context(_SCENARIO_BRIEF, _GA_RESULT, _VALIDATION_REPORT, [], [])
    metrics = _GA_RESULT.best_fitness_result.metrics
    facts = context["facts"]

    for fact_id in ("total_lending_income", "total_borrowing_cost", "net_financing_cost",
                     "threshold_penalties", "minimum_cash_buffer", "cash_utilization"):
        fact = facts[fact_id]
        assert set(fact.keys()) == {"value", "unit_kind", "currency", "scale", "meaning"}
        assert fact["unit_kind"] in {"currency", "ratio", "count", "score"}
        assert fact["scale"] == "absolute"
        assert isinstance(fact["meaning"], str) and fact["meaning"] != ""

    assert facts["total_lending_income"]["value"] == metrics.total_lending_income
    assert facts["net_financing_cost"]["value"] == metrics.net_financing_cost
    assert facts["threshold_penalties"]["value"] == metrics.threshold_penalties
    assert facts["minimum_cash_buffer"]["value"] == metrics.minimum_cash_buffer
    assert facts["cash_utilization"]["unit_kind"] == "ratio"


def test_minimum_cash_buffer_and_threshold_penalties_have_distinct_meanings():
    """The real qwen3:8b failure this fix addresses: a number equal to
    minimum_cash_buffer was labeled "threshold penalty" in Qwen's prose. The two
    fact_ids' meaning text must clearly distinguish them from each other."""

    context = explanation_agent._build_explanation_context(_SCENARIO_BRIEF, _GA_RESULT, _VALIDATION_REPORT, [], [])
    penalty_meaning = context["facts"]["threshold_penalties"]["meaning"].lower()
    buffer_meaning = context["facts"]["minimum_cash_buffer"]["meaning"].lower()

    assert "penalty" in penalty_meaning
    assert "not a" in buffer_meaning or "not the" in buffer_meaning  # explicitly disclaims being a penalty
    assert penalty_meaning != buffer_meaning


# --- grounding must keep rejecting scale (K/M/B) errors, even for real fact values -- #


def test_grounding_rejects_a_real_value_misstated_at_the_wrong_scale():
    """Regression test for a real qwen3:8b failure: total_lending_income
    (225510.95998453052, i.e. ~$225.5 THOUSAND) was misstated as "$225.5 million" --
    1000x off. This must keep failing even though 225.5 is numerically "close" to the
    real value's leading digits -- the million/thousand multiplier must not be dropped."""

    context = explanation_agent._build_explanation_context(_SCENARIO_BRIEF, _GA_RESULT, _VALIDATION_REPORT, [], [])
    text = "Feasible strategy achieved $225.5 million in lending income."

    passed, unsupported = explanation_agent.ground_text(text, context)

    assert passed is False
    assert "$225.5 million" in unsupported


# --- fact_reference_mismatches: semantic check, separate from numeric grounding ----- #


def test_fact_reference_mismatch_detected_when_cited_fact_id_has_the_wrong_value():
    """The real failure mode: Qwen cites fact_id="threshold_penalties" but supplies
    minimum_cash_buffer's numeric value. Grounding may or may not flag the number
    itself (it purely checks whether the number matches ANY fact) -- this checks the
    SEPARATE, semantic fact_id verification catches the mislabeling regardless."""

    report = explanation_agent.explain(
        SCENARIO, _CONFIG, _GA_RESULT, _VALIDATION_REPORT, _SCENARIO_BRIEF,
        client=lambda s, u: _valid_json_response(
            summary="The account breached its threshold, incurring a penalty of $999.",
            cited_facts=[{"fact_id": "threshold_penalties", "value": 999}],
        ),
    )

    assert len(report.fact_reference_mismatches) == 1
    assert "threshold_penalties" in report.fact_reference_mismatches[0]


def test_fact_reference_mismatch_detected_for_an_unknown_fact_id():
    report = explanation_agent.explain(
        SCENARIO, _CONFIG, _GA_RESULT, _VALIDATION_REPORT, _SCENARIO_BRIEF,
        client=lambda s, u: _valid_json_response(
            cited_facts=[{"fact_id": "totally_made_up_metric", "value": 1.0}],
        ),
    )

    assert len(report.fact_reference_mismatches) == 1
    assert "totally_made_up_metric" in report.fact_reference_mismatches[0]


def test_fact_reference_mismatches_empty_when_citation_is_accurate():
    real_income = _GA_RESULT.best_fitness_result.metrics.total_lending_income

    report = explanation_agent.explain(
        SCENARIO, _CONFIG, _GA_RESULT, _VALIDATION_REPORT, _SCENARIO_BRIEF,
        client=lambda s, u: _valid_json_response(
            summary=f"Lending income was ${real_income:.2f}.",
            cited_facts=[{"fact_id": "total_lending_income", "value": real_income}],
        ),
    )

    assert report.fact_reference_mismatches == ()


def test_fact_reference_mismatches_are_independent_of_grounding_passed():
    """A response with zero cited_facts must produce zero fact_reference_mismatches
    (the check is fully optional/additive) regardless of grounding_passed -- the two
    signals must never be conflated into one boolean."""

    report = explanation_agent.explain(
        SCENARIO, _CONFIG, _GA_RESULT, _VALIDATION_REPORT, _SCENARIO_BRIEF,
        client=lambda s, u: _valid_json_response(),  # no "cited_facts" key at all
    )

    assert report.fact_reference_mismatches == ()
    assert isinstance(report.grounding_passed, bool)  # unaffected, computed independently


def test_verify_fact_references_ignores_malformed_entries_without_raising():
    metric_facts = {"total_lending_income": {"value": 100.0, "unit": "x", "meaning": "y"}}

    result = explanation_agent._verify_fact_references(
        ({"fact_id": "total_lending_income"},  # missing "value" -- skipped
         {"value": 5.0},  # missing "fact_id" -- skipped
         "not even a dict",  # skipped
         {"fact_id": "total_lending_income", "value": "not-a-number"}),  # unparseable -- flagged
        metric_facts,
    )

    assert len(result) == 1
    assert "total_lending_income" in result[0]


# ============================================================================ #
# Phase 5: typed fact table + verify_claims (authoritative quantitative provenance)
# ============================================================================ #


def _fact_table():
    return explanation_agent._build_fact_table(_GA_RESULT.best_fitness_result, _VALIDATION_REPORT)


def _breach_validation_report():
    return ValidationReport(
        feasible=True, hard_constraint_violations=0,
        obligations_met=("ob_a",), obligations_unfunded=(),
        threshold_breaches=(
            {"account_id": "acc_a_usd", "currency": "USD", "total_shortfall": 84010823.96456684,
             "breach_tick_count": 2, "first_breach_time": 774, "last_breach_time": 780,
             "total_penalty": 420054.1198228342},
        ),
    )


def _claim(**overrides):
    base = {"text": "", "fact_ids": [], "value": 0, "unit": "currency",
            "currency": "USD", "scale": "absolute"}
    base.update(overrides)
    return base


# --- fact table ------------------------------------------------------------------------ #


def test_fact_table_every_fact_has_valid_unit_kind_and_shape():
    table = _fact_table()
    assert table
    for fact_id, fact in table.items():
        assert set(fact.keys()) == {"value", "unit_kind", "currency", "scale", "meaning", "deny_terms"}
        assert fact["unit_kind"] in {"currency", "ratio", "count", "score"}
        assert fact["scale"] == "absolute"
        assert isinstance(fact["value"], float)


def test_fact_table_aggregate_currency_facts_carry_no_single_currency():
    table = _fact_table()
    for fact_id in ("total_lending_income", "total_borrowing_cost", "net_financing_cost",
                     "threshold_penalties", "minimum_cash_buffer", "peak_cash_usage"):
        assert table[fact_id]["unit_kind"] == "currency"
        assert table[fact_id]["currency"] is None  # mixed / non-FX aggregate


def test_fact_table_registers_net_financing_cost_as_its_own_fact():
    table = _fact_table()
    assert "net_financing_cost" in table
    assert table["net_financing_cost"]["value"] == _GA_RESULT.best_fitness_result.metrics.net_financing_cost


def test_fact_table_exposes_collection_count_facts():
    table = _fact_table()
    assert table["obligations_met_count"]["unit_kind"] == "count"
    assert table["obligations_met_count"]["value"] == float(len(_VALIDATION_REPORT.obligations_met))
    assert "obligations_unfunded_count" in table
    assert "threshold_breach_count" in table


def test_fact_table_flattens_per_breach_facts_into_first_class_ids():
    table = explanation_agent._build_fact_table(_GA_RESULT.best_fitness_result, _breach_validation_report())
    assert table["breach.acc_a_usd.total_penalty"]["value"] == 420054.1198228342
    assert table["breach.acc_a_usd.total_penalty"]["currency"] == "USD"
    assert table["breach.acc_a_usd.total_shortfall"]["value"] == 84010823.96456684
    assert table["breach.acc_a_usd.breach_tick_count"]["unit_kind"] == "count"
    assert table["breach.acc_a_usd.breach_tick_count"]["value"] == 2.0


# --- verify_claims: pass cases ------------------------------------------------------- #


def test_verify_claims_accepts_thousands_scale_currency_reference():
    table = _fact_table()
    income = table["total_lending_income"]["value"]  # actual value for this fixture's GA run
    text = f"Lending income was about ${income / 1000:.4f}K."
    claims = [_claim(text=text, fact_ids=["total_lending_income"], value=income / 1000,
                     unit="currency", currency=None, scale="thousands")]
    result = explanation_agent.verify_claims(claims, text, table)
    assert result.verified is True
    assert result.failures == ()


def test_verify_claims_accepts_negative_net_financing_cost():
    table = _fact_table()
    nfc = table["net_financing_cost"]["value"]
    text = f"Net financing cost was ${nfc:,.2f} (a net gain)."
    claims = [_claim(text=text, fact_ids=["net_financing_cost"], value=nfc,
                     unit="currency", currency=None, scale="absolute")]
    result = explanation_agent.verify_claims(claims, text, table)
    assert result.verified is True


def test_verify_claims_accepts_breach_tick_count():
    table = explanation_agent._build_fact_table(_GA_RESULT.best_fitness_result, _breach_validation_report())
    text = "acc_a_usd breached its threshold on 2 ticks."
    claim = _claim(text=text, fact_ids=["breach.acc_a_usd.breach_tick_count"], value=2,
                   unit="count", scale="absolute")
    claim.pop("currency")
    result = explanation_agent.verify_claims([claim], text, table)
    assert result.verified is True


def test_verify_claims_qualitative_only_response_with_empty_claims_is_verified():
    table = _fact_table()
    prose = "The optimizer funded every obligation with no hard constraint violations."
    result = explanation_agent.verify_claims((), prose, table)
    assert result.verified is True
    assert result.failures == ()


# --- verify_claims: fail cases ----------------------------------------------------- #


def test_verify_claims_rejects_unknown_fact_id():
    table = _fact_table()
    text = "The mystery metric was $5.00."
    claims = [_claim(text=text, fact_ids=["no_such_fact"], value=5, unit="currency", currency=None)]
    result = explanation_agent.verify_claims(claims, text, table)
    assert result.verified is False
    assert any("no_such_fact" in f and "Gate 2" in f for f in result.failures)


def test_verify_claims_rejects_wrong_scale():
    table = _fact_table()
    text = "Feasible strategy achieved $225.5 million in lending income."
    claims = [_claim(text=text, fact_ids=["total_lending_income"], value=225.5,
                     unit="currency", currency=None, scale="millions")]
    result = explanation_agent.verify_claims(claims, text, table)
    assert result.verified is False
    assert any("Gate 3" in f for f in result.failures)


def test_verify_claims_rejects_ratio_presented_as_currency():
    table = _fact_table()
    util = table["cash_utilization"]["value"]
    text = "Cash utilization was worth $0.99."
    claims = [_claim(text=text, fact_ids=["cash_utilization"], value=util,
                     unit="currency", currency="USD", scale="absolute")]
    result = explanation_agent.verify_claims(claims, text, table)
    assert result.verified is False
    assert any("Gate 4" in f for f in result.failures)


def test_verify_claims_rejects_aggregate_claiming_a_specific_currency():
    table = _fact_table()
    income = table["total_lending_income"]["value"]
    text = f"Lending income was ${income:,.2f} USD."
    claims = [_claim(text=text, fact_ids=["total_lending_income"], value=income,
                     unit="currency", currency="USD", scale="absolute")]
    result = explanation_agent.verify_claims(claims, text, table)
    assert result.verified is False
    assert any("Gate 5" in f for f in result.failures)


def test_verify_claims_rejects_exact_value_with_contradictory_meaning():
    """The core case: correct number, wrong meaning. minimum_cash_buffer's exact value,
    correct unit and (mixed) currency -- only Gate 7's deny-term lexicon catches that the
    sentence calls it a 'penalty'."""

    table = _fact_table()
    buf = table["minimum_cash_buffer"]["value"]
    text = f"The minimum cash buffer was a ${buf:,.2f} penalty on the USD account."
    claims = [_claim(text=text, fact_ids=["minimum_cash_buffer"], value=buf,
                     unit="currency", currency=None, scale="absolute")]
    result = explanation_agent.verify_claims(claims, text, table)
    assert result.verified is False
    assert any("Gate 7" in f for f in result.failures)


def test_verify_claims_rejects_uncited_numeric_statement():
    table = _fact_table()
    prose = "The optimizer quietly saved an extra $12,345,678.00 for the desk."
    result = explanation_agent.verify_claims((), prose, table)
    assert result.verified is False
    assert any("Gate 8" in f for f in result.failures)


def test_verify_claims_rejects_arithmetic_derived_value_from_two_fact_ids():
    table = _fact_table()
    diff = table["total_lending_income"]["value"] - table["total_borrowing_cost"]["value"]
    text = f"Lending exceeded borrowing by ${diff:,.2f}."
    claims = [_claim(text=text, fact_ids=["total_lending_income", "total_borrowing_cost"],
                     value=diff, unit="currency", currency=None, scale="absolute")]
    result = explanation_agent.verify_claims(claims, text, table)
    assert result.verified is False
    assert any("Gate 3" in f for f in result.failures)


def test_verify_claims_rejects_fabricated_number():
    table = _fact_table()
    text = "The strategy generated an extraordinary $73,555,201.19 in net profit."
    claims = [_claim(text=text, fact_ids=["net_financing_cost"], value=73555201.19,
                     unit="currency", currency=None, scale="absolute")]
    result = explanation_agent.verify_claims(claims, text, table)
    assert result.verified is False


# --- explain(): trust gate + quarantine ------------------------------------------- #


def test_explain_missing_claims_array_marks_verified_false_but_stays_available():
    report = explanation_agent.explain(
        SCENARIO, _CONFIG, _GA_RESULT, _VALIDATION_REPORT, _SCENARIO_BRIEF,
        client=lambda s, u: _valid_json_response(),  # no "claims" key
    )
    assert report.available is True
    assert report.verified is False
    assert any("claims" in vf for vf in report.verification_failures)


def test_explain_old_cited_facts_only_response_is_verified_false():
    resp = _valid_json_response(cited_facts=[{"fact_id": "total_lending_income", "value": 225510.96}])
    report = explanation_agent.explain(
        SCENARIO, _CONFIG, _GA_RESULT, _VALIDATION_REPORT, _SCENARIO_BRIEF, client=lambda s, u: resp,
    )
    assert report.available is True
    assert report.verified is False


def test_explain_quarantines_bad_quant_prose_keeps_qualitative_text():
    bad = json.dumps({
        "summary_text": "The plan was solid overall. A single account incurred a total penalty of $42,000,000.00.",
        "key_findings": ["All obligations were settled without hard violations."],
        "risk_notes": [],
        "recommendation": "Maintain the current approach.",
        "claims": [
            {"text": "A single account incurred a total penalty of $42,000,000.00.",
             "fact_ids": ["minimum_cash_buffer"], "value": -42005411.98,
             "unit": "currency", "currency": None, "scale": "absolute"},
        ],
    })
    report = explanation_agent.explain(
        SCENARIO, _CONFIG, _GA_RESULT, _VALIDATION_REPORT, _SCENARIO_BRIEF, client=lambda s, u: bad,
    )
    assert report.available is True
    assert report.verified is False
    assert report.verification_failures
    assert "The plan was solid overall." in report.summary_text  # qualitative sentence kept
    assert "42,000,000" not in report.summary_text                # bad quantitative sentence quarantined
    assert "All obligations were settled without hard violations." in report.key_findings
    assert any("42" in vf or "penalty" in vf.lower() for vf in report.verification_failures)
    assert _VALIDATION_REPORT.feasible is True                    # deterministic input untouched


def test_explain_verified_true_for_fully_backed_quantitative_response():
    income = _GA_RESULT.best_fitness_result.metrics.total_lending_income
    met = len(_VALIDATION_REPORT.obligations_met)
    summary = f"The optimizer settled all {met} obligations and earned ${income:,.2f} in lending income."
    finding = f"Lending income totalled ${income:,.2f}."
    resp = json.dumps({
        "summary_text": summary,
        "key_findings": [finding],
        "risk_notes": [],
        "recommendation": "Proceed with this strategy.",
        "claims": [
            {"text": summary, "fact_ids": ["total_lending_income"], "value": income,
             "unit": "currency", "currency": None, "scale": "absolute"},
            {"text": finding, "fact_ids": ["total_lending_income"], "value": income,
             "unit": "currency", "currency": None, "scale": "absolute"},
        ],
    })
    report = explanation_agent.explain(
        SCENARIO, _CONFIG, _GA_RESULT, _VALIDATION_REPORT, _SCENARIO_BRIEF, client=lambda s, u: resp,
    )
    assert report.verified is True
    assert report.verification_failures == ()
    assert report.summary_text.startswith("The optimizer settled all")


# --- parser: qwen3:8b + Ollama structured-output shapes ---------------------------- #


def test_parse_json_response_rejects_qwen3_chat_envelope_not_unwrapped():
    """The exact real qwen3:8b + format:'json' failure: a valid-JSON but wrong-shape
    chat envelope. The parser must reject it (-> malformed -> available=False), NOT
    unwrap "content" and treat it as a recommendation."""

    envelope = ('{"role": "assistant", "content": "Okay, let\'s try to figure out what\'s '
                'going on here. The fitness section mentions a total cost of $14,039,379.86..."}')
    assert explanation_agent._parse_json_response(envelope) is None
    assert explanation_agent._parse_text_response(envelope) is None
    assert explanation_agent._parse_response(envelope) is None

    report = explanation_agent.explain(
        SCENARIO, _CONFIG, _GA_RESULT, _VALIDATION_REPORT, _SCENARIO_BRIEF,
        client=lambda s, u: envelope,
    )
    assert report.available is False
    assert "malformed" in report.failure_reason.lower()
    assert report.summary_text == ""
    assert "14,039,379.86" not in report.summary_text  # reasoning content never leaks through


def test_parse_json_response_accepts_schema_constrained_recommendation_object():
    """What Ollama returns once `format` is the explicit JSON Schema + think:false
    (verified by a real call): the required object shape, parsed with claims present."""

    raw = json.dumps({
        "summary_text": "The strategy met all obligations with modest soft-cost exposure.",
        "key_findings": ["All 5 settlement obligations completed within their windows."],
        "risk_notes": ["acc_a_usd breached its threshold."],
        "recommendation": "Proceed; tighten acc_a_usd buffer management.",
        "claims": [
            {"text": "All 5 settlement obligations completed within their windows.",
             "fact_ids": ["obligations_met_count"], "value": 5, "unit": "count",
             "currency": None, "scale": "absolute"},
        ],
    })
    parsed = explanation_agent._parse_json_response(raw)
    assert parsed is not None
    assert parsed["summary"].startswith("The strategy met all obligations")
    assert parsed["claims"] is not None and len(parsed["claims"]) == 1
    assert parsed["claims"][0]["fact_ids"] == ["obligations_met_count"]


# --- prompt: compact sectioned FACT TABLE (Phase 6b context reduction) -------------- #


def test_user_prompt_is_compact_and_lists_every_fact_id_with_value_unit_and_scale():
    context = explanation_agent._build_explanation_context(_SCENARIO_BRIEF, _GA_RESULT, _VALIDATION_REPORT, [], [])
    prompt = explanation_agent._build_user_prompt(context)

    # Every non-breach registered fact appears as one row: id | value | unit | currency | scale | meaning
    for fact_id, f in context["facts"].items():
        cur = f["currency"] if f["currency"] is not None else "null"
        assert f"{fact_id} | {f['value']} | {f['unit_kind']} | {cur} | {f['scale']} | " in prompt, fact_id

    assert "FACT TABLE  (fact_id | value | unit_kind | currency | scale | meaning)" in prompt
    assert "OUTCOME" in prompt and "feasible=true" in prompt
    # markedly smaller than the old ~16 KB blob
    assert len(prompt) < 9000, len(prompt)


def test_user_prompt_lists_the_real_breach_fact_ids_when_breaches_exist():
    report = _breach_validation_report()
    fact_table = explanation_agent._build_fact_table(_GA_RESULT.best_fitness_result, report)
    context = explanation_agent._build_explanation_context(
        _SCENARIO_BRIEF, _GA_RESULT, report, [], [], fact_table=fact_table)
    prompt = explanation_agent._build_user_prompt(context)

    assert "BREACH FACTS" in prompt
    assert "breach.acc_a_usd.total_penalty | 420054.1198228342 | currency | USD | absolute | " in prompt
    assert "breach.acc_a_usd.breach_tick_count | 2.0 | count | null | absolute | " in prompt


def test_user_prompt_breach_facts_section_says_none_when_no_breaches():
    empty = ValidationReport(feasible=True, hard_constraint_violations=0,
                             obligations_met=("ob_a",), obligations_unfunded=())
    context = explanation_agent._build_explanation_context(_SCENARIO_BRIEF, _GA_RESULT, empty, [], [])
    prompt = explanation_agent._build_user_prompt(context)
    assert "BREACH FACTS" in prompt
    assert "\n(none)\n" in prompt


def test_system_prompt_forbids_invented_fact_ids_and_shows_real_examples():
    sp = explanation_agent.SYSTEM_PROMPT
    assert "character-for-character" in sp
    assert '"fact_1"' in sp and '"ob_usd_1"' in sp
    assert "rate/score/grade" in sp  # forbids the 0-100 rubric misuse
    assert "obligations_met_count" in sp and "net_financing_cost" in sp  # concrete valid example ids
    assert '"claims": []' in sp


# --- STRATEGY TIMELINE: real decoded sequence exposed to Qwen, digit-free ----------- #


def _real_validation_report():
    from src.agents.validation_risk_agent import validate

    return validate(SCENARIO, _CONFIG, _GA_RESULT)


_REAL_VR = _real_validation_report()


def test_context_carries_a_compact_digit_free_strategy_timeline():
    from src.analytics.strategy_timeline import compact_timeline_rows

    context = explanation_agent._build_explanation_context(_SCENARIO_BRIEF, _GA_RESULT, _REAL_VR, [], [])
    tl = context["strategy_timeline"]
    assert isinstance(tl, list)
    assert 0 < len(tl) <= len(_REAL_VR.strategy_timeline)  # deduped projection of the real rows
    assert tuple(tl) == compact_timeline_rows(_REAL_VR.strategy_timeline)
    for row in tl:
        assert set(row.keys()) == {"source", "event", "account", "counterparty", "currency", "result"}
        blob = " ".join(str(v) for v in row.values())
        assert not any(ch.isdigit() for ch in blob)  # nothing Qwen can echo as a prose digit


def test_user_prompt_renders_the_strategy_timeline_section_in_order():
    context = explanation_agent._build_explanation_context(_SCENARIO_BRIEF, _GA_RESULT, _REAL_VR, [], [])
    prompt = explanation_agent._build_user_prompt(context)

    assert "STRATEGY TIMELINE" in prompt
    assert "source | event | account | counterparty | currency | result" in prompt

    # isolate the timeline block, then read its rows
    from src.analytics.strategy_timeline import compact_timeline_rows

    block = prompt.split("currency | result)\n", 1)[1].split("\n\nNOTES", 1)[0]
    events_in_prompt = [ln.split(" | ")[1] for ln in block.splitlines() if ln.count(" | ") == 5]
    assert events_in_prompt == [c["event"] for c in compact_timeline_rows(_REAL_VR.strategy_timeline)]
    assert not any(ch.isdigit() for ch in block)  # no clock times / amounts leaked to Qwen


def test_system_prompt_instructs_qwen_to_narrate_the_timeline_conservatively():
    sp = explanation_agent.SYSTEM_PROMPT
    assert "STRATEGY TIMELINE" in sp
    assert "cause -> action -> consequence" in sp
    assert "do NOT write clock times" in sp
    assert "not recorded" in sp


def test_adding_the_timeline_does_not_change_verification_or_trust_behaviour():
    """A fully-backed response still verifies True; an unbacked number is still
    quarantined -- identical to before the timeline existed."""

    income = _GA_RESULT.best_fitness_result.metrics.total_lending_income
    good = json.dumps({
        "summary_text": f"The strategy first borrowed, then lent, and settled every obligation; "
                        f"lending income was ${income:,.2f}.",
        "key_findings": [], "risk_notes": [], "recommendation": "Proceed.",
        "claims": [{"text": f"lending income was ${income:,.2f}.", "fact_ids": ["total_lending_income"],
                    "value": income, "unit": "currency", "currency": None, "scale": "absolute"}],
    })
    r_good = explanation_agent.explain(SCENARIO, _CONFIG, _GA_RESULT, _REAL_VR, _SCENARIO_BRIEF,
                                      client=lambda s, u: good)
    assert r_good.verified is True and r_good.verification_failures == ()

    bad = json.dumps({
        "summary_text": "The strategy quietly booked $91,234,567.00 of extra profit.",
        "key_findings": [], "risk_notes": [], "recommendation": "", "claims": [],
    })
    r_bad = explanation_agent.explain(SCENARIO, _CONFIG, _GA_RESULT, _REAL_VR, _SCENARIO_BRIEF,
                                     client=lambda s, u: bad)
    assert r_bad.verified is False
    assert "91,234,567" not in r_bad.summary_text  # unbacked number quarantined
