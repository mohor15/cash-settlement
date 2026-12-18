"""Phase 3/4: sequences the existing deterministic / LLM-narrated agents in strict order,
with a deterministic Escalation / Human-in-the-Loop gate inserted AFTER validation.

This module is a SEQUENCER, not a decision-maker. It does not retry the GA, does not
alter GAConfig, does not select a different chromosome, does not override or reinterpret
ValidationReport's verdict, does not repair a strategy, and does not branch on anything
resembling LLM/heuristic reasoning. The ONE branch it now contains is driven purely by
the deterministic EscalationDecision (no RNG, clock or LLM anywhere in that decision).

    frozen MarketScenario
            |
            v
    scenario_liquidity_agent.build_scenario_brief   -> ScenarioBrief
            |
            v
    optimization_agent.run_optimization             -> GAResult   (the ONLY GA call site)
            |
            v
    validation_risk_agent.validate                  -> ValidationReport
            |                                          (independent re-decode + re-simulation)
            v
    escalation_gate.evaluate_escalation             -> EscalationDecision   (deterministic, pure)
            |
            +-- status CLEAR / WARNING  --> explanation_agent.explain -> RecommendationReport
            |                                  (the ONLY LLM call site; unchanged prompt,
            |                                   model, fact table, verification, output)
            +-- status ESCALATE / CRITICAL --> explanation_agent.explain is NOT called;
                                               RecommendationReport(available=False, ...)
            v
    AgentPipelineResult(scenario_brief, ga_result, validation_report,
                        escalation_decision, recommendation_report)

No optimization, simulation, fitness, breach, liquidity, narrative, escalation-rule, or
LLM-prompting logic is defined or duplicated here -- every line below is a direct call
to one existing function plus plumbing. Qwen is never reachable except transitively
through explanation_agent.explain(), and only for a CLEAR/WARNING gate result after
steps 1-3 have completed.
"""

from typing import Optional

from src.agents.contracts import AgentPipelineResult, RecommendationReport
from src.agents.escalation_gate import evaluate_escalation
from src.agents.explanation_agent import explain
from src.agents.llm_client import QwenClient
from src.agents.optimization_agent import run_optimization
from src.agents.scenario_liquidity_agent import build_scenario_brief
from src.agents.validation_risk_agent import validate
from src.data.schemas import GAConfig, MarketScenario, RiskGateConfig
from src.optimization.pair_withdraw_stats import PairWithdrawStats


def run_pipeline(
    scenario: MarketScenario,
    config: GAConfig,
    stats: Optional[PairWithdrawStats] = None,
    llm_client: Optional[QwenClient] = None,
    gate_config: Optional[RiskGateConfig] = None,
) -> AgentPipelineResult:
    """Runs Scenario & Liquidity -> Optimization -> Validation & Risk -> Escalation Gate
    -> (only if CLEAR/WARNING) Explanation & Recommendation, strictly in that order,
    exactly once each, on `scenario` throughout (never regenerated or swapped
    mid-pipeline).

    `config`/`stats` pass through unchanged to run_optimization. `llm_client` passes
    through unchanged to explanation_agent.explain (defaults to the project's configured
    client). `gate_config` (defaults to RiskGateConfig()) is the deterministic escalation
    policy -- this function does not read or modify any of them.

    When the Escalation Gate returns ESCALATE or CRITICAL the downstream explanation call
    is WITHHELD and `recommendation_report` is a valid RecommendationReport with
    `available=False` naming the escalation. The explanation workflow itself (prompt,
    model, fact table, claim verification, output structure) is byte-for-byte unchanged
    for CLEAR/WARNING.
    """

    scenario_brief = build_scenario_brief(scenario)
    ga_result = run_optimization(scenario, config, stats=stats)
    validation_report = validate(scenario, config, ga_result)

    escalation_decision = evaluate_escalation(
        ga_result.best_fitness_result.metrics, validation_report, gate_config
    )

    if escalation_decision.requires_human_review:
        recommendation_report = RecommendationReport(
            summary_text="",
            available=False,
            failure_reason=(
                f"withheld pending human review -- Escalation Gate status="
                f"{escalation_decision.status.value}; reasons: "
                + ("; ".join(escalation_decision.reasons) or "see triggered_rules")
            ),
        )
    else:
        recommendation_report = explain(
            scenario, config, ga_result, validation_report, scenario_brief, client=llm_client
        )

    return AgentPipelineResult(
        scenario_brief=scenario_brief,
        ga_result=ga_result,
        validation_report=validation_report,
        escalation_decision=escalation_decision,
        recommendation_report=recommendation_report,
    )
