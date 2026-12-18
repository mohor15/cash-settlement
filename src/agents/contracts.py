"""Plain-data contracts exchanged between agents (Phase 1 of the agent/orchestration
layer -- see the architecture proposal for the full design).

Every field on every contract below is a plain, JSON-serializable value (str, int,
float, bool, tuple, dict) -- never a live `MarketScenario`, `Chromosome`, or `GAConfig`
reference. This is deliberate, not incidental: an agent that only ever receives and
returns these contracts physically cannot mutate optimizer state, because it is never
handed a reference to any object the optimizer/simulator still owns. Scenario-side
objects in src/data/schemas.py are already `frozen=True`; these contracts extend that
same immutability guarantee to the agent layer itself (`@dataclass(frozen=True)` here
too, so an agent cannot even mutate a contract it was handed).

Phase 1 actively uses `ScenarioBrief` (defined now, shape-tested now; not yet populated
by a producing agent -- the Scenario & Liquidity Agent that builds one is a later phase)
and `ValidationReport` (built and returned by validation_risk_agent.py). `RecommendationReport`
is defined for interface stability but not yet produced or consumed by anything -- the
Explanation & Recommendation Agent that would build one is also a later phase.
"""

from dataclasses import dataclass, field

from src.data.enums import EscalationStatus
from src.optimization.ga_engine import GAResult


@dataclass(frozen=True)
class ScenarioBrief:
    """Structured, plain-data summary of a frozen MarketScenario. No live scenario
    reference -- every field is already-extracted, JSON-serializable data."""

    scenario_id: str
    accounts_summary: tuple[dict, ...] = ()
    obligations_summary: tuple[dict, ...] = ()
    projected_pressure_points: tuple[dict, ...] = ()


@dataclass(frozen=True)
class ValidationReport:
    """Deterministic, independently-recomputed verdict on one GA-produced best
    chromosome. Every field here is derived by validation_risk_agent.py re-decoding and
    re-simulating the chromosome itself -- none of it is copied uncritically from the
    GA's own self-reported FitnessResult (see `independent_recheck_matches_ga`).

    `strategy_timeline` is ADDITIVE and purely presentational: a compact, chronological,
    structured list of the winning strategy's actual decoded actions and their simulator
    consequences (one plain dict per economically meaningful event), built by
    src/analytics/strategy_timeline.py from the SAME re-simulation this agent already
    runs -- no extra simulation, no recomputed business rules. It is never read by any
    feasibility/gate/verifier logic; it exists so the pipeline story and the Explanation
    Agent can narrate what the strategy DID rather than reconstruct it from aggregate
    counts."""

    feasible: bool
    hard_constraint_violations: int
    obligations_met: tuple[str, ...]
    obligations_unfunded: tuple[str, ...]
    threshold_breaches: tuple[dict, ...] = ()
    cumulative_mechanism_flagged: tuple[dict, ...] = ()
    no_op_actions: tuple[str, ...] = ()
    independent_recheck_matches_ga: bool = True
    mismatch_details: tuple[str, ...] = ()
    strategy_timeline: tuple[dict, ...] = ()
    # --- Realism-constraint findings (ADDITIVE, presentational unless noted). All empty
    #     tuples when the corresponding MarketScenario.realism.* flag is off, so the
    #     report is identical to before for the default demo scenario. Derived by the
    #     validator's OWN independent re-simulation via src/analytics/realism_diagnostics.py.
    rail_cutoff_violations: tuple[str, ...] = ()          # obligation ids that missed a payment-rail cutoff
    # NOTE: rail-cutoff misses ALSO already show up in `obligations_unfunded` and
    # `hard_constraint_violations` above -- this field just names WHICH ones and WHY.
    counterparty_exposure_flagged: tuple[dict, ...] = ()  # {bank_id, peak_exposure, limit, breached}
    deferred_credits: tuple[dict, ...] = ()               # {kind, account_id, currency, amount, origin_time, available_time}
    realism_notional_rejections: tuple[str, ...] = ()     # FX/borrow/exposure limit rejections (soft no-ops)
    # --- Deterministic diagnostics consumed by the Escalation Gate (ADDITIVE). Both are
    #     derived by the validator's OWN re-simulation via src/analytics/realism_diagnostics.py.
    borrowing_utilization: tuple[dict, ...] = ()          # {facility_id, bank_id, currency, peak_drawn, max_amount, max_intraday_draw, binding_cap, utilization_pct}
    deadline_pressure: tuple[dict, ...] = ()              # {obligation_id, account_id, settle_time, effective_release_deadline, slack_minutes, fed_by_deferred_credit}


@dataclass(frozen=True)
class RecommendationReport:
    """Produced by explanation_agent.py (Phase 4) -- the ONLY contract whose
    `summary_text`/`key_findings`/`recommendation` fields may contain LLM-generated
    prose. Every other field on every other contract in this module is pure deterministic
    Python output; this is the one place natural-language text enters the pipeline, and
    it is clearly walled off here rather than mixed into ScenarioBrief/ValidationReport.

    Grounding fields make the trust boundary explicit and auditable:
      - `grounding_facts_used`: the deterministic facts actually supplied to the LLM
        (never facts it claims to have used but weren't given).
      - `unsupported_claims`: numeric tokens in the LLM's own text that could NOT be
        matched (within formatting tolerance) to any supplied deterministic fact --
        flagged, never silently corrected or dropped. Purely NUMERIC -- a number that
        happens to match some unrelated fact's value still passes it. One reconciliation
        with the stronger check: a token whose MAGNITUDE matches a fact that a fully
        `verify_claims`-verified claim already vouches for is NOT flagged here (it is a
        sign/phrasing choice -- e.g. "net financing INCOME of $X" for a fact of -X --
        that Gate 3, which is sign-aware, already validated at the claim level).
      - `fact_reference_mismatches`: a SEPARATE, semantic check. The LLM is asked to
        name which `fact_id` (see explanation_agent.py's `metric_facts`) backs each
        numeric claim it makes; entries here are claims whose stated fact_id either
        doesn't exist or whose true value doesn't match what the LLM claimed for it --
        e.g. citing fact_id="threshold_penalties" but stating minimum_cash_buffer's
        number. This catches "right number, wrong meaning" errors that numeric-only
        grounding cannot: a number can be unsupported (`unsupported_claims`) OR
        correctly grounded but semantically misattributed (`fact_reference_mismatches`)
        OR both are empty (no issue detected of either kind, though this remains a
        lightweight check, not full semantic verification -- see explanation_agent.py).
      - `grounding_passed`: True only if `unsupported_claims` is empty. This is now a
        SECONDARY numeric backstop -- `verified` below is the authoritative trust signal.
      - `verified`: the AUTHORITATIVE trust signal, set by explanation_agent.verify_claims().
        For a parseable Qwen response it is True only when EVERY quantitative sentence in
        the published prose is backed by a structured claim that references a registered
        fact_id whose value, unit_kind, currency and scale all agree, and whose wording
        does not contradict that fact's meaning (a tiny deny-term lexicon). A response
        with no `claims` array fails closed (`verified=False`). Verification failure
        never raises and never alters the deterministic ScenarioBrief/GAResult/
        ValidationReport.
      - `verification_failures`: gate-labelled, human-readable reasons `verified` is
        False, plus one entry per quantitative statement that was QUARANTINED (removed
        from `summary_text`/`key_findings`/`recommendation`) because it could not be
        verified. Number-free qualitative prose is left visible.
      - `available`/`failure_reason`: whether an explanation was produced at all (an
        LLM/API failure, timeout, missing configuration, or malformed response leaves
        `available=False` with a human-readable reason here, WITHOUT altering or
        discarding the deterministic ScenarioBrief/GAResult/ValidationReport that were
        already computed -- see explanation_agent.py's failure-handling contract)."""

    summary_text: str
    grounding_facts_used: tuple[str, ...] = ()
    key_findings: tuple[str, ...] = ()
    recommendation: str = ""
    unsupported_claims: tuple[str, ...] = ()
    fact_reference_mismatches: tuple[str, ...] = ()
    grounding_passed: bool = True
    verified: bool = True
    verification_failures: tuple[str, ...] = ()
    available: bool = True
    failure_reason: str = ""


@dataclass(frozen=True)
class EscalationDecision:
    """Verdict of the deterministic Escalation / Human-in-the-Loop gate
    (src/agents/escalation_gate.py), computed AFTER the Validation & Risk Agent has
    independently re-decoded and re-simulated the GA winner.

    Pure, plain-data, auditable: produced by declarative rules operating on a single
    Evidence bundle built from the existing SimulationMetrics + ValidationReport +
    realism diagnostics. NO LLM, RNG, clock, optimization or simulation is involved, so
    identical inputs always yield an equal EscalationDecision.

      - status: the maximum severity over every triggered rule (CLEAR when none).
      - requires_human_review: True iff status is ESCALATE or CRITICAL. When True the
        orchestrator does NOT invoke the downstream explanation/recommendation workflow.
      - reasons: human-readable messages for the ESCALATE/CRITICAL rules that fired.
      - warnings: human-readable messages for the WARNING rules that fired -- retained
        in full even when a higher-severity rule sets `status`, never hidden.
      - triggered_rules: every fired rule's stable id, sorted -- the complete audit trail.
      - evidence: the JSON-serializable metric values the decision was made from.
      - risk_score: an informational weighted tally (100*critical + 10*escalate + 1*warning).
        It is NEVER the decision mechanism -- `status` is decided solely by rule severity.
      - policy_version: identifies the rule set / semantics used (bump on any rule change).
    """

    status: EscalationStatus
    requires_human_review: bool
    reasons: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    triggered_rules: tuple[str, ...] = ()
    evidence: dict = field(default_factory=dict)
    risk_score: int = 0
    policy_version: str = "1"


@dataclass(frozen=True)
class AgentPipelineResult:
    """Phase 3/4: the orchestrator's output -- one field per pipeline stage, in
    execution order (scenario_brief, ga_result, validation_report, escalation_decision,
    recommendation_report).

    `escalation_decision` (ADDITIVE) is produced by the deterministic Escalation Gate
    AFTER validation. When its status is ESCALATE or CRITICAL the orchestrator withholds
    the downstream explanation/recommendation call, and `recommendation_report` is a
    valid RecommendationReport with `available=False` and a `failure_reason` naming the
    escalation -- never a missing field.

    Note on `ga_result`: unlike the other three fields, this one is the exact
    `GAResult` object `optimization_agent.run_optimization()` returned -- which
    transitively holds a `Chromosome` (`ga_result.best_chromosome`) -- so it is not
    "pure data" in the same strict sense as the others. This mirrors an
    already-established Phase 1 precedent: `validation_risk_agent.validate()` already
    accepts a raw `GAResult` as an argument for the same reason (it needs the actual
    chromosome to independently re-decode and re-simulate). The guarantee this contract
    still provides is narrower but real: the orchestrator creates no NEW mutable state
    of its own here, and being `frozen=True` means nothing can reassign
    `AgentPipelineResult.ga_result` to a different object after construction. Callers
    that need a fully JSON-serializable snapshot (e.g. scripts/run_agent_pipeline.py)
    are responsible for flattening `ga_result` themselves via its own already-plain
    sub-fields (`best_fitness_result.fitness`, `.feasible`, `.metrics`, ...) -- this
    contract does not duplicate that flattening.

    `recommendation_report` is always present (never None) -- on any LLM/API failure it
    is still a valid RecommendationReport with `available=False`, never a missing field."""

    scenario_brief: ScenarioBrief
    ga_result: GAResult
    validation_report: ValidationReport
    escalation_decision: EscalationDecision
    recommendation_report: RecommendationReport
