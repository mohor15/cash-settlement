"""ONE real, local Ollama/Qwen integration test -- deliberately kept separate from the
rest of the suite and NOT part of the required test baseline. Skips itself (rather than
failing) if the local Ollama service isn't reachable, since other machines running this
suite may not have Ollama installed/running. This is the ONLY file in the whole test
suite that makes a real network call to Ollama; every other test injects a fake/mock
QwenClient or monkeypatches llm_client's internal HTTP helpers.

Run explicitly with:

    python -m pytest tests/test_ollama_integration.py -v -s
"""

import pytest

from src.agents import llm_client, orchestrator
from src.data.generator import generate_scenario
from src.data.schemas import GAConfig

SCENARIO = generate_scenario(2026)


def _fast_config(**overrides):
    base = dict(population_size=50, generations=25, elite_count=2, tournament_size=3,
                mutation_rate=0.2, crossover_rate=0.8, random_seed=1,
                parallel_evaluation=False, max_discretionary_actions=10)
    base.update(overrides)
    return GAConfig(**base)


def _ollama_reachable() -> bool:
    try:
        llm_client.list_installed_models()
        return True
    except llm_client.OllamaUnavailableError:
        return False


@pytest.mark.skipif(not _ollama_reachable(), reason="local Ollama service is not reachable on this machine")
def test_real_local_ollama_produces_a_recommendation_after_validation():
    model_used = llm_client.resolve_qwen_model()
    assert "qwen" in model_used.lower()

    call_count = {"n": 0}
    real_client = llm_client.get_default_client()

    def counting_client(system_prompt, user_prompt):
        call_count["n"] += 1
        return real_client(system_prompt, user_prompt)

    result = orchestrator.run_pipeline(SCENARIO, _fast_config(), llm_client=counting_client)

    # Qwen must have been invoked exactly once, and the deterministic pipeline stages
    # that ran before it must remain fully authoritative regardless of what Qwen said.
    assert call_count["n"] == 1
    assert result.validation_report.feasible is True
    assert result.validation_report.hard_constraint_violations == 0

    rec = result.recommendation_report
    print(f"\n[integration] model={model_used}")
    print(f"[integration] available={rec.available} verified={rec.verified} "
          f"grounding_passed={rec.grounding_passed} failure_reason={rec.failure_reason!r}")
    print(f"[integration] summary_text={rec.summary_text!r}")
    print(f"[integration] key_findings={rec.key_findings!r}")
    print(f"[integration] recommendation={rec.recommendation!r}")
    print(f"[integration] unsupported_claims={rec.unsupported_claims!r}")
    if rec.verification_failures:
        print("[integration] verification_failures:")
        for vf in rec.verification_failures:
            print(f"[integration]   - {vf}")

    # A real model call can still legitimately fail (timeout, malformed output) or
    # produce prose that fails verification -- both are valid, already-unit-tested
    # outcomes. This test asserts the pipeline behaves correctly either way, records
    # what actually happened above, and never lets Qwen touch feasibility.
    assert isinstance(rec.available, bool)
    assert isinstance(rec.verified, bool)
    if rec.available:
        assert isinstance(rec.grounding_passed, bool)
    else:
        assert rec.failure_reason != ""

    assert result.validation_report.feasible is True  # untouched by the explanation stage
