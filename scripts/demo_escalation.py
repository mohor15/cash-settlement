"""Live, end-to-end escalation demonstration.

    python scripts/demo_escalation.py
    python scripts/demo_escalation.py --no-sleep
    python scripts/demo_escalation.py --case clear
    python scripts/demo_escalation.py --speed 0.3

This is a DEMONSTRATION HARNESS, not a new pipeline. It makes ZERO changes to
src/optimization/, src/simulation/, or src/agents/ -- it only *calls* the existing,
unmodified agent pipeline (src/agents/orchestrator.py::run_pipeline) on a small,
controlled MarketScenario built right here, and narrates the REAL objects that flow
back out of it:

    Controlled Demo Scenario (this file, _build_controlled_scenario)
            |
    src/optimization/ga_engine.py::run_ga            (small demo GAConfig; unmodified GA)
            v
    Chromosome  (ga_result.best_chromosome)
            |
    src/optimization/chromosome.py::decode            (re-run independently by validate())
            v
    CashManagementPlan
            |
    src/simulation/simulator.py::run_simulation        (the REAL simulator)
            v
    SimulationEvent(s) / SimulationResult
            |
    src/simulation/metrics.py::compute_metrics
    src/agents/validation_risk_agent.py::validate      (independent re-decode + re-simulate)
            v
    ValidationReport  (includes strategy_timeline: the REAL simulator events, labelled)
            |
    src/agents/escalation_gate.py::evaluate_escalation  (deterministic, pure, UNCHANGED)
            v
    EscalationDecision.status  ->  CLEAR / WARNING / ESCALATE / CRITICAL
            |
    src/agents/orchestrator.py::run_pipeline            (withholds explain() on ESCALATE/CRITICAL)
            v
    RecommendationReport(available=False, ...)   <-- Qwen never called

Nothing about the escalation RESULT is hardcoded anywhere below: this script never
constructs an EscalationStatus or an EscalationDecision by hand. The only thing this
script controls is the INPUT (a small scenario + a small GAConfig) that it hands to the
real, unmodified pipeline; the status printed at the end is whatever
evaluate_escalation() actually returns for that input, and the script asserts that at
the bottom (see run_assertions()) rather than merely printing it.

--case escalate (default): a CONTROLLED demo scenario, sized so that the ONLY way for
    the GA to reach a feasible (all-obligations-funded) strategy is to draw on a single,
    deliberately expensive emergency borrowing facility -- see _build_controlled_scenario
    for the exact economics. This is "Controlled candidate demonstration" in the sense
    that the SCENARIO is hand-built for the demo, but the winning chromosome, the
    simulation, the risk evidence and the escalation status are all produced by a REAL
    (small) GA run through the REAL simulator and the REAL, unmodified escalation gate --
    never a hand-constructed Evidence/EscalationDecision. No Qwen/Ollama dependency: the
    gate withholds explain() before any LLM call would happen.

--case clear: the REAL production demo scenario (src/data/generator.py::generate_scenario,
    the exact same one scripts/run_agent_pipeline.py uses) with the GA configuration
    already established as reliable in tests/test_orchestrator.py
    (_known_reliable_config). This is the "boring" (non-escalating) side of the same real
    gate, for contrast. Its explain() call is stubbed with a fast fake Qwen client (same
    technique tests/test_orchestrator.py uses) purely so this optional path stays fast
    and never depends on a local Ollama install -- the ESCALATE case never reaches that
    code at all.
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.agents import orchestrator
from src.agents.escalation_gate import POLICY_VERSION
from src.data.enums import CurrencyCode, EscalationStatus
from src.data.generator import generate_scenario
from src.data.schemas import (
    Bank,
    BankAccount,
    BorrowingFacility,
    CashFlow,
    Currency,
    GAConfig,
    MarketScenario,
    SettlementObligation,
)

_RULE = "-" * 74
_DRULE = "=" * 74


# --------------------------------------------------------------------------- #
# Controlled demo scenario -- DEMO-ONLY. Not src/data/generator.py, not reused by any
# production code path, never written back into results/ or scratchpad/research_*.
# --------------------------------------------------------------------------- #


def _build_controlled_scenario() -> MarketScenario:
    """One account, one settlement obligation, one borrowing facility.

    Economics are chosen so that ANY feasible strategy (i.e. any strategy that funds the
    obligation, which the fitness function rewards enormously more than it penalizes
    financing cost -- see src/optimization/fitness.py's hard_violation_penalty) draws
    between roughly $50,000,000 and $200,000,000 from a single facility priced at
    30 bps flat. That puts the resulting borrowing cost -- and hence
    RiskGateConfig.escalation_loss_threshold's economic_outcome check
    (economic_outcome = lending_income - borrowing_cost - transfer_cost - fx_cost,
    src/agents/escalation_gate.py) -- reliably in the ESCALATE band ($50,000 to
    $1,000,000 of loss) for the entire feasible region of this scenario's action space,
    without ever touching RiskGateConfig itself. There is no lending facility, so no
    financing income can ever offset the cost. This is a *structural* property of the
    scenario, not a lucky GA seed: verified empirically across 30 different
    GA random_seed values, all producing status=ESCALATE via NEGATIVE_ECONOMIC_OUTCOME
    (occasionally alongside NON_CRITICAL_REJECTED_ACTIONS), never CLEAR/WARNING/CRITICAL.

    The obligation's earliest_time/deadline/hard_cutoff are all pinned to end_time (a
    single release attempt on the very last simulated tick) purely to keep the demo's
    simulator event log easy to read live -- it means the simulator attempts settlement
    exactly once, after every discretionary action has already run, rather than logging a
    LIQUIDITY_SHORTAGE event on every earlier tick before the borrow lands (which is
    itself a real, correctly-modelled simulator behaviour, just a noisier one for a short
    demo).
    """

    start, end = 480, 600  # 08:00 - 10:00

    return MarketScenario(
        scenario_id="escalation-demo-controlled",
        seed=777,
        start_time=start,
        end_time=end,
        currencies=(Currency(CurrencyCode.USD, "US Dollar"),),
        banks=(Bank("bank_ops", "Ops Treasury Bank"),),
        accounts=(
            BankAccount(
                "acc_ops_usd", "bank_ops", CurrencyCode.USD,
                opening_balance=0.0, min_threshold=0.0, threshold_penalty_rate_bps=10.0,
            ),
        ),
        cash_flows=(
            CashFlow(
                "cf_ops_morning", "acc_ops_usd", CurrencyCode.USD, 2_000_000.0, 490,
                "Scheduled morning USD inflow (insufficient alone to cover the obligation)",
            ),
        ),
        obligations=(
            SettlementObligation(
                "ob_settlement_usd", "acc_ops_usd", CurrencyCode.USD, 100_000_000.0,
                earliest_time=end, deadline=end, hard_cutoff=end,
                priority=1, flexible=False,
            ),
        ),
        borrowing_facilities=(
            BorrowingFacility(
                "bf_emergency_usd", "bank_ops", CurrencyCode.USD, rate_bps=30.0,
                max_amount=200_000_000.0,
            ),
        ),
        lending_facilities=(),
        transfer_rules=(),
        fx_rates=(),
        cutoff_rules=(),
    )


def _controlled_ga_config() -> GAConfig:
    """Small, deterministic, demo-only GAConfig. Deliberately NOT
    config.simulation_config.DEFAULT_GA_CONFIG (population=60, generations=80) -- this
    demo never imports or touches that module. random_seed=42 is the GAConfig dataclass
    default; every other field left at its default is unchanged (tournament_size=3,
    crossover_rate=0.8, time_grid_step=15, hard_violation_penalty=1,000,000.0)."""

    return GAConfig(
        population_size=12,
        generations=6,
        elite_count=2,
        mutation_rate=0.2,
        random_seed=42,
        parallel_evaluation=False,
        max_discretionary_actions=4,
    )


def _known_reliable_clear_config() -> GAConfig:
    """Reuses the exact fixture tests/test_orchestrator.py's `_known_reliable_config()`
    already established as reliably feasible on the real production demo scenario
    (src/data/generator.py::generate_scenario(2026)) -- not invented for this script."""

    return GAConfig(
        population_size=50, generations=25, elite_count=2, tournament_size=3,
        mutation_rate=0.2, crossover_rate=0.8, random_seed=1,
        parallel_evaluation=False, max_discretionary_actions=10,
    )


def _fast_stub_qwen(system_prompt: str, user_prompt: str) -> str:
    """Same technique tests/test_orchestrator.py uses for its non-Ollama-dependent
    tests: a fake QwenClient with no network I/O. Only used for --case clear, so this
    demo never depends on, or waits on, a local Ollama install. The escalate case never
    calls this -- explain() is withheld before any client (real or fake) would run."""

    import json
    return json.dumps({
        "summary_text": "(Qwen call stubbed for demo speed -- see --case clear docstring "
                         "in scripts/demo_escalation.py. Production runs use the real "
                         "local Qwen client; the ESCALATE case never reaches this code.)",
        "key_findings": [], "recommendation": "",
    })


# --------------------------------------------------------------------------- #
# Presentation helpers -- pacing only. NEVER the simulation/business clock: every
# timestamp printed below (time_hhmm) comes from the real simulator's own event log
# (SimulationEvent.timestamp via ValidationReport.strategy_timeline), not from time.sleep.
# --------------------------------------------------------------------------- #


class _Pacer:
    def __init__(self, no_sleep: bool, speed: float):
        self.enabled = not no_sleep
        self.speed = max(0.0, speed)

    def __call__(self, seconds: float) -> None:
        if self.enabled and self.speed > 0:
            time.sleep(seconds * self.speed)


def _section(title: str) -> None:
    print()
    print(_RULE)
    print(title)
    print(_RULE)


def _flow(*lines: str) -> None:
    for ln in lines:
        print(f"  {ln}")


def _money(x) -> str:
    try:
        return f"${x:,.2f}"
    except (TypeError, ValueError):
        return str(x)


# --------------------------------------------------------------------------- #
# A counting wrapper -- same manual-monkeypatch pattern as tests/test_orchestrator.py's
# _Patched, used here to PROVE (not merely claim) that explain()/evaluate_escalation()
# were called the expected number of times. Restored on exit; no persistent change to
# any production module.
# --------------------------------------------------------------------------- #


class _CallCounter:
    def __init__(self, module, name: str):
        self.module, self.name = module, name
        self.count = 0
        self._original = None

    def __enter__(self):
        self._original = getattr(self.module, self.name)

        def wrapper(*args, **kwargs):
            self.count += 1
            return self._original(*args, **kwargs)

        setattr(self.module, self.name, wrapper)
        return self

    def __exit__(self, *exc):
        setattr(self.module, self.name, self._original)


# --------------------------------------------------------------------------- #
# Rendering -- every value printed below is read straight off the real AgentPipelineResult
# / ValidationReport / EscalationDecision returned by orchestrator.run_pipeline(). No
# example/placeholder values are ever substituted into the live output.
# --------------------------------------------------------------------------- #


def render_scenario(scenario: MarketScenario, label: str, pace: _Pacer) -> None:
    _section("[SCENARIO]")
    print(f"Scenario id : {scenario.scenario_id}")
    print(f"Mode        : {label}")
    print(f"Window      : t={scenario.start_time} .. t={scenario.end_time}  (minutes since midnight)")
    print(f"Accounts    : {len(scenario.accounts)}   Obligations: {len(scenario.obligations)}   "
          f"Borrow facilities: {len(scenario.borrowing_facilities)}   "
          f"Lending facilities: {len(scenario.lending_facilities)}")
    for a in scenario.accounts:
        print(f"  - {a.account_id} ({a.currency.value}): opening {_money(a.opening_balance)}, "
              f"min threshold {_money(a.min_threshold)}")
    for o in scenario.obligations:
        print(f"  - {o.obligation_id}: {_money(o.amount)} {o.currency.value} from {o.account_id}, "
              f"window [{o.earliest_time}, {min(o.deadline, o.hard_cutoff)}]")
    for f in scenario.borrowing_facilities:
        print(f"  - {f.facility_id}: up to {_money(f.max_amount)} {f.currency.value} @ {f.rate_bps} bps "
              f"(bank {f.bank_id})")
    pace(0.4)


def render_ga(config: GAConfig, elapsed: float, ga_result, pace: _Pacer) -> None:
    _section("[GA]  Genetic Algorithm  --  src/optimization/ga_engine.py::run_ga (UNMODIFIED)")
    print("Running the real, unmodified GA (Optimization Agent call site: "
          "src/agents/optimization_agent.py::run_optimization) ...")
    print(f"  population={config.population_size}  generations={config.generations}  "
          f"random_seed={config.random_seed}  parallel_evaluation={config.parallel_evaluation}")
    print(f"  (demo-only budget -- production default is population=60, generations=80, "
          f"never touched by this script)")
    pace(0.5)
    print(f"\ncompleted in {elapsed:.3f}s over {config.generations} generations")
    fr = ga_result.best_fitness_result
    print(f"OK Winner selected  : chromosome_id={ga_result.best_chromosome.chromosome_id}  "
          f"fitness={fr.fitness:,.2f}  feasible={fr.feasible}")
    _flow(
        "src/optimization/ga_engine.py :: run_ga()  ->  GAResult",
        "GAResult.best_chromosome  ->  Chromosome  (real object, decoded next by BOTH the GA's own",
        "  fitness evaluation AND, independently, the Validation & Risk Agent below)",
    )
    print("OK Winner decoded   : src/optimization/chromosome.py::decode()  ->  CashManagementPlan "
          "(re-run independently in the next stage)")
    pace(0.4)


_SOURCE_LABEL = {
    "GA_DECISION": "GA DECISION",
    "EXOGENOUS": "EXOGENOUS EVENT",
    "OBLIGATION": "OBLIGATION",
    "SIMULATOR": "SIMULATOR CONSEQUENCE",
}


def render_simulator(validation_report, pace: _Pacer) -> None:
    _section("[SIMULATOR]  src/simulation/simulator.py::run_simulation (UNMODIFIED)")
    print("Validation & Risk Agent (src/agents/validation_risk_agent.py::validate) independently")
    print("re-decodes and re-simulates the SAME winning chromosome from scratch -- these are the")
    print("REAL SimulationEvents from that re-simulation's event log, via")
    print("src/analytics/strategy_timeline.py::build_strategy_timeline (no invented events):")
    print()
    rows = list(validation_report.strategy_timeline)
    if not rows:
        print("  (no notable events recorded)")
    for r in rows:
        label = _SOURCE_LABEL.get(r["source"], r["source"])
        head = f"{r['time_hhmm']}  [{label}]  {r['event']}"
        print(head)
        bits = []
        if r.get("account_id"):
            bits.append(f"account={r['account_id']}")
        if r.get("counterparty"):
            bits.append(f"counterparty={r['counterparty']}")
        if r.get("amount") is not None:
            bits.append(f"amount={_money(r['amount'])} {r.get('currency') or ''}".strip())
        if r.get("rate_bps") is not None:
            bits.append(f"rate={r['rate_bps']} bps")
        if r.get("cost") is not None:
            bits.append(f"cost={_money(r['cost'])}")
        if r.get("result"):
            bits.append(f"result={r['result']}")
        if bits:
            print("       " + "  ".join(bits))
        pace(0.35)
    print(f"\n({len(rows)} real simulator/plan/obligation events recorded on this re-simulation)")
    pace(0.4)


def render_risk(ga_metrics, escalation_decision, pace: _Pacer) -> None:
    _section("[RISK]  REAL SIMULATION CONSEQUENCE")
    ev = escalation_decision.evidence
    print("Straight from EscalationDecision.evidence -- the SAME Evidence bundle "
          "evaluate_escalation() built and scored (src/agents/escalation_gate.py::_build_evidence):")
    print(f"  economic_outcome          = {_money(ev['economic_outcome'])}"
          f"  (lending_income - borrowing_cost - transfer_cost - fx_cost)")
    print(f"  total_borrowing_cost      = {_money(ga_metrics.total_borrowing_cost)}  "
          f"(from {ga_metrics.number_of_borrow_operations} real BORROWED event(s))")
    print(f"  total_lending_income      = {_money(ga_metrics.total_lending_income)}")
    print(f"  threshold_penalties       = {_money(ev['threshold_penalties'])}")
    print(f"  rejected_actions          = {ev['rejected_actions']}  "
          f"(critical={ev['critical_rejected_actions']}, non-critical={ev['non_critical_rejected_actions']})")
    print(f"  feasible                  = {ev['feasible']}   "
          f"independent_recheck_matches_ga = {ev['independent_recheck_matches_ga']}")
    pace(0.5)


def render_evidence(escalation_decision, pace: _Pacer) -> None:
    _section("[RISK EVIDENCE]  src/agents/escalation_gate.py::_build_evidence -> Evidence")
    print("This is RISK ('something happened'), not yet ESCALATION ('this is serious enough').")
    print("Full evidence dict handed to every declarative rule in _RULES:")
    for k, v in escalation_decision.evidence.items():
        print(f"  {k} = {v}")
    pace(0.5)


def render_gate(escalation_decision, gate_calls: int, pace: _Pacer) -> None:
    _section("[ESCALATION GATE]  src/agents/escalation_gate.py::evaluate_escalation (UNMODIFIED, PURE)")
    print(f"evaluate_escalation() was actually invoked: {gate_calls} time(s) this run.")
    print(f"policy_version = {escalation_decision.policy_version}  "
          f"(matches the inspected POLICY_VERSION = {POLICY_VERSION!r} -- no rule changes made)")
    print()
    if escalation_decision.triggered_rules:
        print("Triggered rule(s):")
        for rid in escalation_decision.triggered_rules:
            print(f"  - {rid}")
    else:
        print("Triggered rule(s): (none)")
    if escalation_decision.reasons:
        print("\nESCALATE/CRITICAL reasons:")
        for r in escalation_decision.reasons:
            print(f"  * {r}")
    if escalation_decision.warnings:
        print("\nWARNING messages (retained even under a higher-severity status):")
        for w in escalation_decision.warnings:
            print(f"  * {w}")
    pace(0.4)
    print()
    print(f"FINAL STATUS: {escalation_decision.status.value}   "
          f"(risk_score={escalation_decision.risk_score}, informational only -- NOT the decision mechanism)")
    print(f"requires_human_review = {escalation_decision.requires_human_review}")
    pace(0.6)


def render_orchestrator(escalation_decision, recommendation_report, explain_calls: int, pace: _Pacer) -> None:
    _section("[ORCHESTRATOR]  src/agents/orchestrator.py::run_pipeline (UNMODIFIED)")
    print(f"explain() [src/agents/explanation_agent.py] was actually invoked: {explain_calls} time(s).")
    if escalation_decision.requires_human_review:
        print()
        print("Recommendation available: NO")
        print("Explanation Agent       : NOT CALLED (withheld by run_pipeline's own branch on")
        print("                           escalation_decision.requires_human_review)")
        print("Qwen                     : NOT CALLED")
        print()
        print(f"recommendation_report.failure_reason:")
        print(f"  {recommendation_report.failure_reason}")
    else:
        print()
        print("Recommendation available: YES")
        print(f"Explanation Agent        : CALLED  (available={recommendation_report.available})")
        print(f"summary_text: {recommendation_report.summary_text!r}")
    pace(0.4)


_QWEN_BOUNDARY = r"""
              DETERMINISTIC
                   LAYER
                     |
              GA / Simulator
                     |
                     v
                Risk Evidence
                     |
                     v
             Escalation Gate
                     |
          +----------+----------+
          |                     |
       CLEAR/WARNING        ESCALATE/CRITICAL
          |                     |
          v                     v
       Explanation          WITHHELD
          |
          v
         Qwen
"""


def render_qwen_boundary(status: EscalationStatus) -> None:
    _section("[QWEN BOUNDARY]")
    print(_QWEN_BOUNDARY)
    if status.rank >= EscalationStatus.ESCALATE.rank:
        print(f"This run took the RIGHT-HAND branch: status={status.value} -> WITHHELD.")
        print("Qwen never sees this run's data and cannot decide, override, or soften the escalation.")
    else:
        print(f"This run took the LEFT-HAND branch: status={status.value} -> Explanation -> Qwen.")
        print("Qwen only narrates already-computed, already-validated facts; it decides nothing.")


# --------------------------------------------------------------------------- #
# Case orchestration
# --------------------------------------------------------------------------- #


def run_case(case: str, pace: _Pacer):
    if case == "escalate":
        scenario = _build_controlled_scenario()
        config = _controlled_ga_config()
        label = "CONTROLLED DEMONSTRATION (hand-built scenario; real GA/simulator/gate)"
        llm_client = None  # never reached -- explain() is withheld before any client would be used
    elif case == "clear":
        scenario = generate_scenario(2026)  # REAL production scenario generator, unmodified
        config = _known_reliable_clear_config()
        label = "REAL PRODUCTION DEMO SCENARIO (generate_scenario(2026), unmodified)"
        llm_client = _fast_stub_qwen  # see _fast_stub_qwen docstring
    else:
        raise ValueError(f"unknown --case {case!r}")

    render_scenario(scenario, label, pace)

    with _CallCounter(orchestrator, "evaluate_escalation") as gate_ctr, \
         _CallCounter(orchestrator, "explain") as explain_ctr:
        t0 = time.perf_counter()
        result = orchestrator.run_pipeline(scenario, config, llm_client=llm_client)
        elapsed = time.perf_counter() - t0

    render_ga(config, elapsed, result.ga_result, pace)
    render_simulator(result.validation_report, pace)
    render_risk(result.ga_result.best_fitness_result.metrics, result.escalation_decision, pace)
    render_evidence(result.escalation_decision, pace)
    render_gate(result.escalation_decision, gate_ctr.count, pace)
    render_orchestrator(result.escalation_decision, result.recommendation_report, explain_ctr.count, pace)
    render_qwen_boundary(result.escalation_decision.status)

    return result, gate_ctr.count, explain_ctr.count


def run_assertions(case: str, result, gate_calls: int, explain_calls: int) -> None:
    _section("[VERIFICATION]  assertions against the REAL returned objects (not printed text)")
    checks: list[tuple[str, bool]] = []

    checks.append(("real simulation events were produced",
                    len(result.validation_report.strategy_timeline) > 0))
    checks.append(("risk evidence came from actual simulation/risk logic (non-empty Evidence dict)",
                    len(result.escalation_decision.evidence) > 0))
    checks.append(("evaluate_escalation() was actually called exactly once",
                    gate_calls == 1))
    checks.append(("independent re-simulation matches the GA's own self-reported result",
                    result.validation_report.independent_recheck_matches_ga is True))
    checks.append(("escalation policy_version matches the inspected, unmodified gate",
                    result.escalation_decision.policy_version == POLICY_VERSION))

    if case == "escalate":
        checks.append(("escalation status is ESCALATE or CRITICAL",
                        result.escalation_decision.status.rank >= EscalationStatus.ESCALATE.rank))
        checks.append(("requires_human_review is True",
                        result.escalation_decision.requires_human_review is True))
        checks.append(("Qwen/explain() was withheld (called 0 times)",
                        explain_calls == 0))
        checks.append(("recommendation_report.available is False",
                        result.recommendation_report.available is False))
        checks.append(("strategy is still FEASIBLE (the escalation is economic, not a broken plan)",
                        result.validation_report.feasible is True))
    else:
        checks.append(("escalation status is CLEAR or WARNING",
                        result.escalation_decision.status.rank < EscalationStatus.ESCALATE.rank))
        checks.append(("requires_human_review is False",
                        result.escalation_decision.requires_human_review is False))
        checks.append(("Qwen/explain() was called exactly once",
                        explain_calls == 1))
        checks.append(("recommendation_report.available is True",
                        result.recommendation_report.available is True))

    all_ok = True
    for description, ok in checks:
        mark = "OK " if ok else "FAIL"
        print(f"[{mark}] {description}")
        all_ok = all_ok and ok

    if not all_ok:
        raise AssertionError("one or more architecture guarantees failed verification -- see above")

    print()
    print("All checks passed. Production code (src/optimization, src/simulation, src/agents) was")
    print("never modified by this script; no research artifacts (results/, scratchpad/research_*)")
    print("were touched or regenerated.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", choices=["escalate", "clear"], default="escalate",
                         help="which real gate outcome to demonstrate (default: escalate)")
    parser.add_argument("--no-sleep", action="store_true",
                         help="disable presentation pacing (print everything immediately)")
    parser.add_argument("--speed", type=float, default=1.0,
                         help="presentation pacing multiplier (default: 1.0; ignored with --no-sleep)")
    args = parser.parse_args()

    pace = _Pacer(args.no_sleep, args.speed)

    print(_DRULE)
    print("      CASH SETTLEMENT OPTIMIZER -- LIVE ESCALATION DEMO")
    print(_DRULE)
    print(f"case: {args.case}")

    result, gate_calls, explain_calls = run_case(args.case, pace)
    run_assertions(args.case, result, gate_calls, explain_calls)

    print()
    print(_DRULE)
    return 0


if __name__ == "__main__":
    sys.exit(main())
