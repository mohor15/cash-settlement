import json

from src.agents import llm_client, orchestrator
from src.agents.contracts import (
    AgentPipelineResult,
    EscalationDecision,
    RecommendationReport,
    ScenarioBrief,
    ValidationReport,
)
from src.data.enums import EscalationStatus
from src.data.generator import generate_scenario
from src.data.schemas import Chromosome, FitnessResult, GAConfig, SimulationMetrics
from src.optimization.ga_engine import GAResult, GenerationStat

SCENARIO = generate_scenario(2026)


def _known_reliable_config(**overrides):
    """population=50/generations=25/random_seed=1/parallel=False: the exact fixture
    already established as reliably reaching feasible=True with 5/5 obligations for
    this frozen scenario (see tests/test_ga.py's
    test_ga_improves_fitness_and_converges_toward_feasibility), reused here rather than
    inventing a new one. Runs in ~1s."""

    base = dict(population_size=50, generations=25, elite_count=2, tournament_size=3,
                mutation_rate=0.2, crossover_rate=0.8, random_seed=1,
                parallel_evaluation=False, max_discretionary_actions=10)
    base.update(overrides)
    return GAConfig(**base)


class _Patched:
    """Minimal manual monkeypatch: swaps a module attribute, restores it on exit --
    matches this project's plain-function testing style (no unittest.mock elsewhere in
    the suite)."""

    def __init__(self, module, name, replacement):
        self.module, self.name, self.replacement = module, name, replacement
        self._original = None

    def __enter__(self):
        self._original = getattr(self.module, self.name)
        setattr(self.module, self.name, self.replacement)
        return self

    def __exit__(self, *exc):
        setattr(self.module, self.name, self._original)


def _stub_ga_result() -> GAResult:
    metrics = SimulationMetrics(hard_constraint_violations=0, settlement_obligations_met=5)
    fitness_result = FitnessResult(chromosome_id="stub", fitness=1.0, metrics=metrics, feasible=True)
    chromosome = Chromosome(chromosome_id="stub", obligation_genes=[], action_genes=[])
    return GAResult(best_chromosome=chromosome, best_fitness_result=fitness_result,
                     history=[GenerationStat(generation=0, best_fitness=1.0, avg_fitness=1.0, feasible_count=1)])


def _stub_scenario_brief(scenario) -> ScenarioBrief:
    return ScenarioBrief(scenario_id=scenario.scenario_id)


def _stub_validation_report(scenario, config, ga_result) -> ValidationReport:
    return ValidationReport(feasible=True, hard_constraint_violations=0, obligations_met=(), obligations_unfunded=())


def _stub_recommendation_report(scenario, config, ga_result, validation_report, scenario_brief, client=None) -> RecommendationReport:
    return RecommendationReport(summary_text="stub explanation")


def _fast_fake_qwen_client(system_prompt, user_prompt) -> str:
    """A fake QwenClient (no network I/O) injected into the "real end-to-end" tests
    below, which otherwise run the actual GA/validation and would silently fall through
    to get_default_client() -> a real ~110s local Ollama call per test if no client were
    injected. Only the explicit Ollama-unavailability test below intentionally exercises
    the default client path."""

    return json.dumps({"summary_text": "fast fake explanation for orchestrator tests",
                        "key_findings": [], "recommendation": ""})


# --- ordering / call-count tests: fully stubbed, no real GA run ------------------- #


def test_agent_call_order_is_scenario_then_optimization_then_validation_then_explanation():
    call_order = []

    def fake_brief(scenario):
        call_order.append("scenario")
        return _stub_scenario_brief(scenario)

    def fake_optimize(scenario, config, stats=None):
        call_order.append("optimization")
        return _stub_ga_result()

    def fake_validate(scenario, config, ga_result):
        call_order.append("validation")
        return _stub_validation_report(scenario, config, ga_result)

    def fake_explain(scenario, config, ga_result, validation_report, scenario_brief, client=None):
        call_order.append("explanation")
        return _stub_recommendation_report(scenario, config, ga_result, validation_report, scenario_brief, client)

    with _Patched(orchestrator, "build_scenario_brief", fake_brief), \
         _Patched(orchestrator, "run_optimization", fake_optimize), \
         _Patched(orchestrator, "validate", fake_validate), \
         _Patched(orchestrator, "explain", fake_explain):
        orchestrator.run_pipeline(SCENARIO, _known_reliable_config())

    assert call_order == ["scenario", "optimization", "validation", "explanation"]


def test_scenario_brief_is_produced_before_optimization_is_called():
    events = []

    def fake_brief(scenario):
        events.append("brief_built")
        return _stub_scenario_brief(scenario)

    def fake_optimize(scenario, config, stats=None):
        assert "brief_built" in events  # the brief must already exist by this point
        events.append("optimization_called")
        return _stub_ga_result()

    with _Patched(orchestrator, "build_scenario_brief", fake_brief), \
         _Patched(orchestrator, "run_optimization", fake_optimize), \
         _Patched(orchestrator, "validate", lambda s, c, g: _stub_validation_report(s, c, g)), \
         _Patched(orchestrator, "explain", lambda s, c, g, v, b, client=None: _stub_recommendation_report(s, c, g, v, b, client)):
        orchestrator.run_pipeline(SCENARIO, _known_reliable_config())

    assert events == ["brief_built", "optimization_called"]


def test_qwen_explanation_is_never_called_before_validation():
    events = []

    def fake_validate(scenario, config, ga_result):
        events.append("validation_called")
        return _stub_validation_report(scenario, config, ga_result)

    def fake_explain(scenario, config, ga_result, validation_report, scenario_brief, client=None):
        assert "validation_called" in events  # validation must already have run
        events.append("explanation_called")
        return _stub_recommendation_report(scenario, config, ga_result, validation_report, scenario_brief, client)

    with _Patched(orchestrator, "run_optimization", lambda s, c, stats=None: _stub_ga_result()), \
         _Patched(orchestrator, "validate", fake_validate), \
         _Patched(orchestrator, "explain", fake_explain):
        orchestrator.run_pipeline(SCENARIO, _known_reliable_config())

    assert events == ["validation_called", "explanation_called"]


def test_optimization_agent_is_called_exactly_once():
    call_count = {"n": 0}

    def fake_optimize(scenario, config, stats=None):
        call_count["n"] += 1
        return _stub_ga_result()

    with _Patched(orchestrator, "run_optimization", fake_optimize), \
         _Patched(orchestrator, "explain", lambda s, c, g, v, b, client=None: _stub_recommendation_report(s, c, g, v, b, client)):
        orchestrator.run_pipeline(SCENARIO, _known_reliable_config())

    assert call_count["n"] == 1


def test_validation_agent_is_called_exactly_once():
    call_count = {"n": 0}

    def fake_validate(scenario, config, ga_result):
        call_count["n"] += 1
        return _stub_validation_report(scenario, config, ga_result)

    with _Patched(orchestrator, "run_optimization", lambda s, c, stats=None: _stub_ga_result()), \
         _Patched(orchestrator, "validate", fake_validate), \
         _Patched(orchestrator, "explain", lambda s, c, g, v, b, client=None: _stub_recommendation_report(s, c, g, v, b, client)):
        orchestrator.run_pipeline(SCENARIO, _known_reliable_config())

    assert call_count["n"] == 1


def test_explanation_agent_qwen_is_called_at_most_once():
    call_count = {"n": 0}

    def fake_explain(scenario, config, ga_result, validation_report, scenario_brief, client=None):
        call_count["n"] += 1
        return _stub_recommendation_report(scenario, config, ga_result, validation_report, scenario_brief, client)

    with _Patched(orchestrator, "run_optimization", lambda s, c, stats=None: _stub_ga_result()), \
         _Patched(orchestrator, "validate", lambda s, c, g: _stub_validation_report(s, c, g)), \
         _Patched(orchestrator, "explain", fake_explain):
        orchestrator.run_pipeline(SCENARIO, _known_reliable_config())

    assert call_count["n"] <= 1
    assert call_count["n"] == 1


def test_the_same_scenario_object_flows_through_all_four_stages():
    seen = {}

    def fake_brief(scenario):
        seen["brief"] = scenario
        return _stub_scenario_brief(scenario)

    def fake_optimize(scenario, config, stats=None):
        seen["optimize"] = scenario
        return _stub_ga_result()

    def fake_validate(scenario, config, ga_result):
        seen["validate"] = scenario
        return _stub_validation_report(scenario, config, ga_result)

    def fake_explain(scenario, config, ga_result, validation_report, scenario_brief, client=None):
        seen["explain"] = scenario
        return _stub_recommendation_report(scenario, config, ga_result, validation_report, scenario_brief, client)

    with _Patched(orchestrator, "build_scenario_brief", fake_brief), \
         _Patched(orchestrator, "run_optimization", fake_optimize), \
         _Patched(orchestrator, "validate", fake_validate), \
         _Patched(orchestrator, "explain", fake_explain):
        orchestrator.run_pipeline(SCENARIO, _known_reliable_config())

    assert seen["brief"] is SCENARIO
    assert seen["optimize"] is SCENARIO
    assert seen["validate"] is SCENARIO
    assert seen["explain"] is SCENARIO


def test_deterministic_outputs_remain_unchanged_after_explanation_stage():
    """Explanation runs LAST -- its stub here deliberately returns a fixed, generic
    RecommendationReport, and the test asserts the earlier three outputs are exactly
    what the (also stubbed) earlier stages produced, proving explain() cannot mutate or
    override them."""

    stub_ga = _stub_ga_result()

    with _Patched(orchestrator, "run_optimization", lambda s, c, stats=None: stub_ga), \
         _Patched(orchestrator, "validate", lambda s, c, g: _stub_validation_report(s, c, g)), \
         _Patched(orchestrator, "explain", lambda s, c, g, v, b, client=None: _stub_recommendation_report(s, c, g, v, b, client)):
        result = orchestrator.run_pipeline(SCENARIO, _known_reliable_config())

    assert result.ga_result is stub_ga
    assert result.validation_report.feasible is True
    assert result.validation_report.hard_constraint_violations == 0
    assert result.recommendation_report.summary_text == "stub explanation"


# --- real end-to-end tests: small but genuine GA/validation, LLM stage stubbed ------ #
# (a fast fake QwenClient is injected throughout this section -- see
# _fast_fake_qwen_client -- so these tests never depend on, or wait on, real Ollama;
# only test_pipeline_still_produces_a_full_result_when_ollama_is_unavailable below
# deliberately exercises the real default-client path, with Ollama itself faked out.)


def test_pipeline_runs_end_to_end_on_the_real_frozen_scenario():
    result = orchestrator.run_pipeline(SCENARIO, _known_reliable_config(), llm_client=_fast_fake_qwen_client)
    assert isinstance(result, AgentPipelineResult)


def test_pipeline_result_contains_all_four_outputs():
    result = orchestrator.run_pipeline(SCENARIO, _known_reliable_config(), llm_client=_fast_fake_qwen_client)
    assert isinstance(result.scenario_brief, ScenarioBrief)
    assert result.ga_result is not None
    assert isinstance(result.validation_report, ValidationReport)
    assert isinstance(result.recommendation_report, RecommendationReport)


def test_pipeline_still_produces_a_full_result_when_ollama_is_unavailable():
    """Simulates the local Ollama service being unreachable (without a real network
    call, by monkeypatching llm_client's internal implementation) -- explain() must
    catch this and degrade gracefully, leaving the rest of the pipeline (including
    feasibility) fully intact. Uses the DEFAULT (uninjected) client path."""

    real_impl = llm_client._ollama_qwen_client

    def fake_unreachable(system_prompt, user_prompt):
        raise llm_client.OllamaUnavailableError("simulated: Ollama not reachable")

    llm_client._ollama_qwen_client = fake_unreachable
    try:
        result = orchestrator.run_pipeline(SCENARIO, _known_reliable_config())
    finally:
        llm_client._ollama_qwen_client = real_impl

    assert result.recommendation_report.available is False
    assert "OllamaUnavailableError" in result.recommendation_report.failure_reason
    assert result.validation_report.feasible is True
    assert result.validation_report.hard_constraint_violations == 0


def test_known_scenario_validates_as_feasible_with_all_obligations_met():
    result = orchestrator.run_pipeline(SCENARIO, _known_reliable_config(), llm_client=_fast_fake_qwen_client)
    report = result.validation_report
    assert report.feasible is True
    assert report.hard_constraint_violations == 0
    assert len(report.obligations_met) == 5
    assert len(report.obligations_unfunded) == 0


def test_independent_recheck_matches_ga_remains_true():
    result = orchestrator.run_pipeline(SCENARIO, _known_reliable_config(), llm_client=_fast_fake_qwen_client)
    assert result.validation_report.independent_recheck_matches_ga is True
    assert result.validation_report.mismatch_details == ()


def test_pipeline_is_deterministic_across_repeated_runs():
    config = _known_reliable_config()
    first = orchestrator.run_pipeline(SCENARIO, config, llm_client=_fast_fake_qwen_client)
    second = orchestrator.run_pipeline(SCENARIO, config, llm_client=_fast_fake_qwen_client)

    assert first.scenario_brief == second.scenario_brief
    assert first.ga_result.best_fitness_result.fitness == second.ga_result.best_fitness_result.fitness
    assert first.validation_report == second.validation_report


def test_scenario_is_not_mutated_by_the_pipeline():
    import copy

    before = copy.deepcopy(SCENARIO)
    orchestrator.run_pipeline(SCENARIO, _known_reliable_config(), llm_client=_fast_fake_qwen_client)
    assert SCENARIO == before


# --- Escalation / HITL gate wiring ------------------------------------------------- #


def _forced_decision(status: EscalationStatus) -> EscalationDecision:
    return EscalationDecision(
        status=status,
        requires_human_review=status in (EscalationStatus.ESCALATE, EscalationStatus.CRITICAL),
        reasons=("forced for test",) if status in (EscalationStatus.ESCALATE, EscalationStatus.CRITICAL) else (),
        triggered_rules=("FORCED_RULE",) if status is not EscalationStatus.CLEAR else (),
    )


def test_gate_runs_after_validation_and_before_explanation():
    events = []

    def fake_validate(scenario, config, ga_result):
        events.append("validation")
        return _stub_validation_report(scenario, config, ga_result)

    def fake_gate(metrics, validation_report, gate_config=None):
        assert "validation" in events  # gate must see the validated result
        events.append("gate")
        return _forced_decision(EscalationStatus.CLEAR)

    def fake_explain(scenario, config, ga_result, validation_report, scenario_brief, client=None):
        assert events[-1] == "gate"  # explanation is strictly after the gate
        events.append("explanation")
        return _stub_recommendation_report(scenario, config, ga_result, validation_report, scenario_brief, client)

    with _Patched(orchestrator, "run_optimization", lambda s, c, stats=None: _stub_ga_result()), \
         _Patched(orchestrator, "validate", fake_validate), \
         _Patched(orchestrator, "evaluate_escalation", fake_gate), \
         _Patched(orchestrator, "explain", fake_explain):
        result = orchestrator.run_pipeline(SCENARIO, _known_reliable_config())

    assert events == ["validation", "gate", "explanation"]
    assert result.escalation_decision.status is EscalationStatus.CLEAR


def test_clear_result_invokes_the_existing_explanation_workflow_unchanged():
    calls = {"explain": 0}

    def fake_explain(scenario, config, ga_result, validation_report, scenario_brief, client=None):
        calls["explain"] += 1
        return _stub_recommendation_report(scenario, config, ga_result, validation_report, scenario_brief, client)

    with _Patched(orchestrator, "run_optimization", lambda s, c, stats=None: _stub_ga_result()), \
         _Patched(orchestrator, "validate", lambda s, c, g: _stub_validation_report(s, c, g)), \
         _Patched(orchestrator, "evaluate_escalation", lambda m, v, gc=None: _forced_decision(EscalationStatus.CLEAR)), \
         _Patched(orchestrator, "explain", fake_explain):
        result = orchestrator.run_pipeline(SCENARIO, _known_reliable_config())

    assert calls["explain"] == 1
    assert result.recommendation_report.summary_text == "stub explanation"
    assert result.recommendation_report.available is True


def test_warning_result_still_invokes_the_explanation_workflow():
    calls = {"explain": 0}

    def fake_explain(scenario, config, ga_result, validation_report, scenario_brief, client=None):
        calls["explain"] += 1
        return _stub_recommendation_report(scenario, config, ga_result, validation_report, scenario_brief, client)

    with _Patched(orchestrator, "run_optimization", lambda s, c, stats=None: _stub_ga_result()), \
         _Patched(orchestrator, "validate", lambda s, c, g: _stub_validation_report(s, c, g)), \
         _Patched(orchestrator, "evaluate_escalation", lambda m, v, gc=None: _forced_decision(EscalationStatus.WARNING)), \
         _Patched(orchestrator, "explain", fake_explain):
        result = orchestrator.run_pipeline(SCENARIO, _known_reliable_config())

    assert calls["explain"] == 1
    assert result.escalation_decision.status is EscalationStatus.WARNING
    assert result.escalation_decision.requires_human_review is False
    assert result.recommendation_report.available is True


def test_escalate_result_withholds_the_explanation_workflow():
    calls = {"explain": 0}

    def fake_explain(*a, **k):
        calls["explain"] += 1
        raise AssertionError("explain() must not be called when the gate escalates")

    with _Patched(orchestrator, "run_optimization", lambda s, c, stats=None: _stub_ga_result()), \
         _Patched(orchestrator, "validate", lambda s, c, g: _stub_validation_report(s, c, g)), \
         _Patched(orchestrator, "evaluate_escalation", lambda m, v, gc=None: _forced_decision(EscalationStatus.ESCALATE)), \
         _Patched(orchestrator, "explain", fake_explain):
        result = orchestrator.run_pipeline(SCENARIO, _known_reliable_config())

    assert calls["explain"] == 0
    assert result.escalation_decision.status is EscalationStatus.ESCALATE
    assert result.escalation_decision.requires_human_review is True
    assert result.recommendation_report.available is False
    assert "human review" in result.recommendation_report.failure_reason
    assert "ESCALATE" in result.recommendation_report.failure_reason
    # the deterministic upstream outputs are still fully intact
    assert result.validation_report.feasible is True
    assert result.ga_result is not None


def test_critical_result_withholds_the_explanation_workflow():
    with _Patched(orchestrator, "run_optimization", lambda s, c, stats=None: _stub_ga_result()), \
         _Patched(orchestrator, "validate", lambda s, c, g: _stub_validation_report(s, c, g)), \
         _Patched(orchestrator, "evaluate_escalation", lambda m, v, gc=None: _forced_decision(EscalationStatus.CRITICAL)), \
         _Patched(orchestrator, "explain", lambda *a, **k: (_ for _ in ()).throw(AssertionError("explain called"))):
        result = orchestrator.run_pipeline(SCENARIO, _known_reliable_config())

    assert result.escalation_decision.status is EscalationStatus.CRITICAL
    assert result.escalation_decision.requires_human_review is True
    assert result.recommendation_report.available is False
    assert "CRITICAL" in result.recommendation_report.failure_reason


def test_pipeline_result_carries_a_deterministic_escalation_decision_on_a_real_run():
    config = _known_reliable_config()
    first = orchestrator.run_pipeline(SCENARIO, config, llm_client=_fast_fake_qwen_client)
    second = orchestrator.run_pipeline(SCENARIO, config, llm_client=_fast_fake_qwen_client)

    assert isinstance(first.escalation_decision, EscalationDecision)
    assert first.escalation_decision == second.escalation_decision
    # realism-off demo winner is not a hard/critical failure
    assert first.escalation_decision.status in (EscalationStatus.CLEAR, EscalationStatus.WARNING)
    assert first.escalation_decision.requires_human_review is False
    # CLEAR/WARNING -> the explanation workflow still ran
    assert first.recommendation_report.available is True


def test_pipeline_surfaces_verified_false_for_unverifiable_qwen_without_touching_validation():
    """An unverifiable Qwen response (a dollar figure with no backing claim) must leave
    the pipeline fully intact: available=True, verified=False, feasibility and the GA
    result untouched. The fake client keeps this off the real Ollama path."""

    def unverifiable_client(system_prompt, user_prompt):
        return json.dumps({"summary_text": "We saved $9,999,999.00 this run.",
                            "key_findings": [], "risk_notes": [], "recommendation": ""})

    result = orchestrator.run_pipeline(SCENARIO, _known_reliable_config(), llm_client=unverifiable_client)

    assert result.recommendation_report.available is True
    assert result.recommendation_report.verified is False
    assert result.recommendation_report.verification_failures
    assert result.validation_report.feasible is True
    assert result.validation_report.hard_constraint_violations == 0
    assert result.ga_result.best_fitness_result.feasible is True
