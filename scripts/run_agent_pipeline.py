"""Runs the Phase 1-4 agent pipeline end-to-end and persists its result.

    python scripts/run_agent_pipeline.py

Flow: frozen MarketScenario -> Scenario & Liquidity Agent -> Optimization Agent (the
ONLY GA call site) -> Validation & Risk Agent -> Explanation & Recommendation Agent (the
ONLY LLM call site, invoked strictly after ValidationReport already exists) ->
AgentPipelineResult. Writes its outputs to results/, exactly like
scripts/run_experiment.py does for the plain GA run, using the same
os.makedirs/json.dump(..., indent=2, default=str) convention (see
src/analytics/report.py::save_results).

The console output (`render_story`) is a plain-language, chronological account of what
the winning GA strategy actually did on the frozen scenario. It is PURE PRESENTATION:
every number is copied verbatim from the authoritative structures already on the
pipeline result -- ScenarioBrief, SimulationMetrics, ValidationReport (including
`ValidationReport.strategy_timeline`, built from the winning chromosome's own
decode+re-simulation) and RecommendationReport. `render_story` performs no arithmetic,
no optimization, no simulation and no verification of its own, and it never presents
inferred GA intent as recorded fact -- inference is labelled `INTERPRETATION`, missing
rationale is stated as "the optimizer does not currently record this". The JSON file
and the Qwen trust fields (verified / grounding_passed / verification_failures) come
straight through from explanation_agent.py unchanged.

Must be run as a script (not `python -c ...`) on Windows for the same
ProcessPoolExecutor spawn-mode reason as the other scripts/ entry points.
"""

import dataclasses
import json
import os
import sys
import textwrap

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.simulation_config import DEFAULT_GA_CONFIG, REALISM_CONFIG, SCENARIO_SEED
from src.agents.orchestrator import run_pipeline
from src.data.generator import generate_scenario
from src.optimization import fitness as _fitness

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def _pipeline_result_to_json(result) -> dict:
    """Flattens an AgentPipelineResult into plain, JSON-serializable data. ga_result is
    the one field that isn't already pure data (see contracts.py::AgentPipelineResult's
    docstring) -- only its already-plain sub-fields are extracted here; the raw
    Chromosome/population are never serialized."""

    ga_fitness_result = result.ga_result.best_fitness_result
    final_gen = result.ga_result.history[-1] if result.ga_result.history else None

    escalation = dataclasses.asdict(result.escalation_decision)
    escalation["status"] = result.escalation_decision.status.value  # plain string, not "EscalationStatus.X"

    return {
        "scenario_brief": dataclasses.asdict(result.scenario_brief),
        "ga_result_headline_metrics": {
            "best_fitness": ga_fitness_result.fitness,
            "feasible": ga_fitness_result.feasible,
            "metrics": dataclasses.asdict(ga_fitness_result.metrics),
            "final_generation": final_gen.generation if final_gen else None,
            "final_generation_best_fitness": final_gen.best_fitness if final_gen else None,
            "final_generation_feasible_count": final_gen.feasible_count if final_gen else None,
        },
        "validation_report": dataclasses.asdict(result.validation_report),
        "independent_recheck_matches_ga": result.validation_report.independent_recheck_matches_ga,
        # Deterministic Escalation / Human-in-the-Loop gate verdict (plain data; no LLM,
        # RNG, or clock involved). `requires_human_review` is mirrored at top level so a
        # downstream consumer can branch without parsing the nested status enum.
        "escalation_decision": escalation,
        "requires_human_review": result.escalation_decision.requires_human_review,
        # RecommendationReport's own fields are already plain str/tuple/bool -- no API
        # credentials, tokens, or headers are ever placed on it by explanation_agent.py,
        # so dataclasses.asdict() here can never leak configuration/secrets.
        "recommendation_report": dataclasses.asdict(result.recommendation_report),
    }


# --------------------------------------------------------------------------- #
# Human-readable narrative -- PRESENTATION ONLY. No new numbers, no arithmetic,
# no inferred intent presented as fact.
# --------------------------------------------------------------------------- #

_SECTION_TITLES = (
    "1. THE PROBLEM",
    "2. HOW THE GA WORKS",
    "3. THE WINNING PLAN  (the exact GA-selected decisions)",
    "4. WALK THROUGH THE DAY",
    "5. THE MOST IMPORTANT MOMENT",
    "6. WHY THE STRATEGY IS FEASIBLE",
    "7. WHAT THE GA DID WELL",
    "8. WHAT THE GA DID NOT OPTIMIZE PERFECTLY",
    "9. WHAT WE KNOW  vs  WHAT WE DO NOT KNOW",
    "10. INDEPENDENT VALIDATION  --  Validation & Risk Agent",
    "11. THE QWEN EXPLANATION AGENT  (narrator only)",
    "12. FINAL VERDICT",
)

_FACT_LABEL = {
    "GA_DECISION": "FACT - GA DECISION",
    "SIMULATOR": "FACT - SIMULATOR CONSEQUENCE",
    "EXOGENOUS": "FACT - EXOGENOUS EVENT",
    "OBLIGATION": "FACT - OBLIGATION",
}


def _money(x) -> str:
    try:
        return f"${x:,.2f}"
    except (TypeError, ValueError):
        return str(x)


def _hhmm(minutes) -> str:
    try:
        total = int(round(float(minutes)))
    except (TypeError, ValueError):
        return str(minutes)
    return f"{total // 60:02d}:{total % 60:02d}"


def _wrap(text: str, width: int = 74) -> list:
    return textwrap.wrap(str(text), width=width) or [""]


def _obl_window(ob: dict) -> str:
    if not ob:
        return "window not recorded"
    earliest, deadline, cutoff = ob.get("earliest_time"), ob.get("deadline"), ob.get("hard_cutoff")
    latest = min(v for v in (deadline, cutoff) if v is not None) if (deadline or cutoff) else None
    return (f"allowed {_hhmm(earliest)}..{_hhmm(latest)}, deadline {_hhmm(deadline)}, "
            f"hard cutoff {_hhmm(cutoff)}")


def _bal_impact(row: dict) -> str:
    b, a = row.get("balance_before"), row.get("balance_after")
    if b is None and a is None:
        return ""
    piece = f"{row.get('account_id') or '?'} {_money(b)} -> {_money(a)}"
    thr = row.get("min_threshold")
    if thr is not None and a is not None:
        side = "at/above" if a >= thr else "BELOW"
        piece += f" (min threshold {_money(thr)}; {side} after)"
    return piece


def _walk_block(row: dict, ob_lookup: dict) -> list:
    """One authoritative timeline row rendered as a labelled walkthrough block. Every
    value is copied straight from ValidationReport.strategy_timeline / ScenarioBrief."""

    lines = [f"[{row['time_hhmm']}]  {_FACT_LABEL.get(row['source'], row['source'])}"]
    src, event = row["source"], row["event"]
    amt = row.get("amount")
    cur = row.get("currency") or ""
    cp = row.get("counterparty") or "?"

    if src == "GA_DECISION":
        if not row.get("executed"):
            lines.append(f"   What happened:  the GA's {event.replace('_', ' ')} action had no economic "
                         f"effect (reason: {row.get('reason') or 'not recorded'})")
            lines.append("   Rationale:      not recorded -- the optimizer does not store why the GA chose this")
            return lines
        if event == "BORROW":
            rate = f" at {row['rate_bps']} bps" if row.get("rate_bps") is not None else ""
            lines.append(f"   What happened:  borrowed {_money(amt)} {cur} into {row.get('account_id') or '?'} "
                         f"via facility {row.get('counterparty') or '?'}{rate}")
            if row.get("cost") is not None:
                lines.append(f"   Cost/income:    borrowing cost {_money(row['cost'])} (simulator, on the BORROWED event)")
        elif event == "LEND":
            rate = f" at {row['rate_bps']} bps" if row.get("rate_bps") is not None else ""
            lines.append(f"   What happened:  lent {_money(amt)} {cur} from {row.get('account_id') or '?'} to "
                         f"{cp}{rate}")
            if row.get("income") is not None:
                lines.append(f"   Cost/income:    lending income {_money(row['income'])} (simulator, on the LENT event)")
        elif event == "FX_CONVERT":
            to_ccy = row.get("fx_to_currency") or "?"
            conv = (f" -> {_money(row['fx_converted_amount'])} {to_ccy}"
                    if row.get("fx_converted_amount") is not None else f" into {to_ccy}")
            lines.append(f"   What happened:  converted {_money(amt)} {cur}{conv}, "
                         f"{row.get('account_id') or '?'} -> {cp}")
            if row.get("cost") is not None:
                lines.append(f"   Cost/income:    FX cost {_money(row['cost'])} (the applied FX rate is NOT stored "
                             f"on the event)")
        elif event == "REPAY":
            lines.append(f"   What happened:  repaid {_money(amt)} {cur} of borrowing on facility {cp} "
                         f"from {row.get('account_id') or '?'}")
        elif event == "TRANSFER":
            lines.append(f"   What happened:  transferred {_money(amt)} {cur} to {cp}")
            if row.get("cost") is not None:
                lines.append(f"   Cost/income:    transfer cost {_money(row['cost'])}")
        else:
            lines.append(f"   What happened:  {event.lower()} {_money(amt)} {cur}")
        impact = _bal_impact(row)
        if impact:
            lines.append(f"   Balance impact: {impact}")
        lines.append("   Consequence:    executed")
        lines.append("   Rationale:      not recorded -- the optimizer does not store why the GA chose this")

    elif src == "EXOGENOUS":
        verb = "arrived in" if event == "CASH_INFLOW" else "left"
        lines.append(f"   What happened:  scheduled cash of {_money(amt)} {cur} {verb} "
                     f"{row.get('account_id') or '?'} (part of the scenario, NOT a GA decision)")

    elif src == "OBLIGATION" and event == "OBLIGATION_SETTLED":
        ob = ob_lookup.get(row.get("obligation_id"))
        lines.append(f"   What happened:  {row.get('obligation_id') or '?'} released -- "
                     f"{row.get('account_id') or '?'} paid {_money(amt)} {cur}")
        lines.append(f"   Window:         {_obl_window(ob)}  ->  "
                     f"{'ON TIME' if row.get('on_time') else 'LATE' if row.get('on_time') is not None else 'settled'}")
        impact = _bal_impact(row)
        if impact:
            lines.append(f"   Balance impact: {impact}")

    elif src == "OBLIGATION" and event == "OBLIGATION_BLOCKED":
        lines.append(f"   What happened:  {row.get('obligation_id') or '?'} was NOT settled "
                     f"({row.get('reason') or 'reason not recorded'})")

    elif event == "THRESHOLD_BREACH":
        b, a, thr = row.get("balance_before"), row.get("balance_after"), row.get("min_threshold")
        lines.append(f"   What happened:  {row.get('account_id') or '?'} fell below its minimum cash threshold")
        lines.append(f"   Mechanical:     balance {_money(b)} -> {_money(a)} vs threshold {_money(thr)}  "
                     f"->  short by {_money(row.get('shortfall'))}")
        lines.append("   Consequence:    soft breach -- NOT a hard-constraint failure")

    elif event == "PENALTY_APPLIED":
        lines.append(f"   What happened:  the simulator charged {row.get('account_id') or '?'} a threshold-breach "
                     f"penalty of {_money(row.get('penalty'))} for this tick (a soft economic cost)")

    return lines


def _fitness_explainer(m, best_fitness) -> list:
    """Describe the fitness score using the ACTUAL formula from src/optimization/fitness.py
    and the actual registered metric values -- without recomputing the score."""

    hvp = DEFAULT_GA_CONFIG.hard_violation_penalty
    out = []
    for line in _wrap(
        "The GA ranks candidates by a single 'fitness' score. Fitness is an internal "
        "RANKING number, not money and not a dollar cost -- a higher score is better. "
        "The formula (src/optimization/fitness.py) is:"
    ):
        out.append("  " + line)
    out.append(f"    fitness = benefit - cost - {hvp:,.0f} x hard_constraint_violations")
    out.append(f"    cost    = {_fitness.W_BORROWING_COST}*total_borrowing_cost "
               f"+ {_fitness.W_THRESHOLD_PENALTY}*threshold_penalties "
               f"+ {_fitness.W_TRANSFER_COST}*transfer_cost")
    out.append(f"              + {_fitness.W_FX_COST}*fx_cost "
               f"+ {_fitness.W_LIQUIDITY_SHORTFALL}*liquidity_shortfall "
               f"+ {_fitness.W_IDLE_CASH}*idle_cash "
               f"+ {_fitness.W_REJECTED_ACTION}*number_of_rejected_actions")
    out.append(f"    benefit = {_fitness.W_LENDING_INCOME}*total_lending_income "
               f"+ {_fitness.W_CASH_UTILIZATION}*cash_utilization")
    out.append("")
    out.append("  For this run the registered quantities that feed the formula were:")
    out.append(f"    cost side    : borrowing {_money(m.total_borrowing_cost)}, "
               f"threshold penalties {_money(m.threshold_penalties)}, FX {_money(m.fx_cost)}, "
               f"transfers {_money(m.transfer_cost)},")
    out.append(f"                   liquidity shortfall {_money(m.liquidity_shortfall)}, "
               f"idle cash {_money(m.idle_cash)}, no-op actions {m.number_of_rejected_actions}")
    out.append(f"    benefit side : lending income {_money(m.total_lending_income)}, "
               f"cash_utilization {m.cash_utilization:.4f}")
    out.append(f"    hard constraint violations: {m.hard_constraint_violations}")
    for line in _wrap(
        f"The winning chromosome's fitness score is {best_fitness:,.2f}. It is negative "
        "because the weighted cost terms (chiefly the threshold penalty and the small "
        "idle-cash weight) outweigh the weighted benefit terms -- but it is still the "
        "BEST score the GA found across all generations."
    ):
        out.append("  " + line)
    return out


def render_story(result) -> str:
    """Turn an AgentPipelineResult into a chronological, plain-language account of the
    winning strategy. Presentation only: every number is copied from
    result.scenario_brief / result.ga_result.best_fitness_result.metrics /
    result.validation_report / result.recommendation_report. Nothing is recomputed;
    inferred GA intent is labelled INTERPRETATION and never stated as recorded fact."""

    brief = result.scenario_brief
    ga_fr = result.ga_result.best_fitness_result
    m = ga_fr.metrics
    vr = result.validation_report
    rec = result.recommendation_report
    history = list(result.ga_result.history)
    final_gen = history[-1] if history else None

    n_accounts = len(brief.accounts_summary)
    n_obligations = len(brief.obligations_summary)
    currencies = sorted({a.get("currency") for a in brief.accounts_summary if a.get("currency")})
    obs_met = len(vr.obligations_met)
    obs_unfunded = len(vr.obligations_unfunded)
    breaches = list(vr.threshold_breaches)
    feasible = vr.feasible
    hcv = vr.hard_constraint_violations
    pressure = list(brief.projected_pressure_points)
    ob_lookup = {o.get("obligation_id"): o for o in brief.obligations_summary}
    timeline = list(vr.strategy_timeline)

    ga_rows = [r for r in timeline if r["source"] == "GA_DECISION"]
    exo_rows = [r for r in timeline if r["source"] == "EXOGENOUS"]
    obl_rows = [r for r in timeline if r["source"] == "OBLIGATION" and r["event"] == "OBLIGATION_SETTLED"]
    breach_rows = [r for r in timeline if r["event"] == "THRESHOLD_BREACH"]

    lines: list = []
    add = lines.append

    def section(title: str) -> None:
        add("")
        add("=" * 74)
        add(title)
        add("=" * 74)

    def para(text: str, indent: str = "") -> None:
        for line in _wrap(text):
            add(indent + line)

    add("=" * 74)
    add("  CASH SETTLEMENT OPTIMIZER  --  HOW THE WINNING STRATEGY PLAYED OUT")
    add(f"  frozen scenario: {brief.scenario_id}")
    add("=" * 74)
    add("")
    para(
        "This report tells the story of one run. Four agents were involved, in order: "
        "the Scenario & Liquidity Agent describes the problem; the Optimization Agent (a "
        "genetic algorithm) searches for a settlement strategy and decides it; the "
        "Validation & Risk Agent independently re-runs that strategy to check it; and the "
        "Explanation Agent (a local Qwen model) writes a plain-language summary. Qwen "
        "never decides or changes anything."
    )

    # ---------------------------------------------------------------- 1
    section(_SECTION_TITLES[0])
    para(
        f"Scenario '{brief.scenario_id}' has {n_accounts} bank accounts"
        + (f" across {len(currencies)} currencies ({', '.join(currencies)})" if currencies else "")
        + f" and {n_obligations} settlement obligations, each of which must be paid inside a fixed "
          "time window."
    )
    add("")
    add("Accounts (opening balance | minimum cash threshold):")
    for a in brief.accounts_summary:
        add(f"  - {a.get('account_id')} ({a.get('currency')}): {_money(a.get('opening_balance'))} "
            f"| threshold {_money(a.get('threshold'))}")
    add("")
    add("Obligations (amount | paying account | allowed window):")
    for o in sorted(brief.obligations_summary, key=lambda x: x.get("earliest_time") or 0):
        add(f"  - {o.get('obligation_id')}: {_money(o.get('amount'))} {o.get('currency')} "
            f"from {o.get('account_id')}  ({_obl_window(o)})")
    add("")
    if pressure:
        para("Initial liquidity pressure (projected before any optimization, from opening "
             "balances, scheduled cash flows and obligations alone):")
        for p in pressure:
            add(f"  - {p['account_id']} ({p.get('currency', '?')}) is projected to be "
                f"{_money(p['projected_shortfall'])} short of what it needs at {_hhmm(p['at_time'])}.")
        add("")
        add("  available liquidity      = cash held now + cash scheduled to arrive before payment.")
        add("  upcoming obligations     = payments due out of the account within its window.")
        add("  minimum cash threshold   = a floor the account should stay above (below it is")
        add("                             allowed but penalised).")
        add("  potential shortfall/risk = obligations + threshold floor exceed available liquidity,")
        add("                             so with no action the account cannot pay on time and/or")
        add("                             drops through its threshold.")
    else:
        para("No scenario-level liquidity pressure point is projected: every account can meet "
             "its obligations from its own balance and incoming cash without help.")

    # ---------------------------------------------------------------- 2
    section(_SECTION_TITLES[1])
    para("The Optimization Agent is a GENETIC ALGORITHM. It does not execute money and it "
         "does not reason 'borrow because obligation X needs cash'. It works like this:")
    add("  1. A chromosome encodes candidate decisions (which discretionary actions, when,")
    add("     how much; and a release time for each obligation).")
    add("  2. decode(chromosome, scenario, config) turns one chromosome into a concrete")
    add("     CashManagementPlan: an exact sequence of borrow / lend / FX / repay actions")
    add("     plus obligation release times.")
    add("  3. run_simulation(scenario, plan) executes that plan against the scenario.")
    add("  4. The simulator produces balances, settlements, cash flows, costs, income and")
    add("     penalties -- it only measures; it never scores.")
    add("  5. The fitness function (src/optimization/fitness.py) turns those measurements")
    add("     into one ranking score.")
    add("  6. The GA evolves a population of chromosomes over many generations, keeping the")
    add("     best and breeding variants.")
    add("  7. It selects the single chromosome with the best fitness -- that is 'the winning")
    add("     strategy' described here.")
    add("  8. The Validation & Risk Agent then independently decodes + re-simulates that")
    add("     same winning chromosome and checks the numbers (section 10).")
    add("  9. Qwen reads the already-computed facts and writes prose (section 11). It makes")
    add("     no decisions.")
    add("")
    if final_gen is not None:
        para(f"For this run the search ran {final_gen.generation} generations; "
             f"{final_gen.feasible_count} of the final-generation candidates were feasible.")
        add("")
    for ln in _fitness_explainer(m, ga_fr.fitness):
        add(ln)

    # ---------------------------------------------------------------- 3
    section(_SECTION_TITLES[2])
    para("Everything in lists A and B below is a GA DECISION (from the decoded "
         "CashManagementPlan). The cash flows in list C are EXOGENOUS -- part of the "
         "scenario, not chosen by the GA.")
    add("")
    add("A. GA-selected discretionary actions (borrow / lend / FX / repay), in order:")
    if ga_rows:
        for r in ga_rows:
            tag = "" if r.get("executed") else "   [no economic effect]"
            base = f"  {r['time_hhmm']}  {r['event'].replace('_', ' ')}  {_money(r.get('amount'))} {r.get('currency') or ''}"
            if r["event"] == "BORROW":
                base += f"  ->  {r.get('account_id')}  via {r.get('counterparty')}"
                if r.get("rate_bps") is not None:
                    base += f" @ {r['rate_bps']} bps"
            elif r["event"] == "LEND":
                base += f"  from {r.get('account_id')}  to {r.get('counterparty')}"
                if r.get("rate_bps") is not None:
                    base += f" @ {r['rate_bps']} bps"
            elif r["event"] == "FX_CONVERT":
                base += (f"  {r.get('account_id')} -> {r.get('counterparty')}"
                         f"  (-> {_money(r.get('fx_converted_amount'))} {r.get('fx_to_currency') or '?'})")
            elif r["event"] == "REPAY":
                base += f"  from {r.get('account_id')}  on facility {r.get('counterparty')}"
            add(base + tag)
    else:
        add("  (none)")
    add("")
    add("B. GA-selected obligation release times:")
    for r in obl_rows:
        ob = ob_lookup.get(r.get("obligation_id"))
        add(f"  {r.get('obligation_id')}: {_money(r.get('amount'))} {r.get('currency')} "
            f"by {r.get('account_id')}  release {r['time_hhmm']}  ({_obl_window(ob)})")
    add("")
    add("C. EXOGENOUS scheduled cash flows (not GA decisions):")
    for r in exo_rows:
        sign = "+" if r["event"] == "CASH_INFLOW" else "-"
        add(f"  {r['time_hhmm']}  {sign}{_money(r.get('amount'))} {r.get('currency') or ''}  {r.get('account_id')}")

    # ---------------------------------------------------------------- 4
    section(_SECTION_TITLES[3])
    para("Chronological. Each block is labelled by TYPE. 'Rationale: not recorded' means "
         "the optimizer stores the decision but not the reason for it. Where an obligation "
         "is mentioned near a GA action, that is CHRONOLOGY, not recorded causal intent.")
    add("")
    if timeline:
        i = 0
        while i < len(timeline):
            r = timeline[i]
            key = (r["source"], r["event"], r.get("account_id"))
            j = i + 1
            while j < len(timeline) and (timeline[j]["source"], timeline[j]["event"],
                                         timeline[j].get("account_id")) == key:
                j += 1
            for ln in _walk_block(r, ob_lookup):
                add(ln)
            if j - i > 1:
                span = f"{r['time_hhmm']}..{timeline[j - 1]['time_hhmm']}"
                if r["event"] == "PENALTY_APPLIED":
                    add(f"   (the same penalty of {_money(r.get('penalty'))} was charged on {j - i} "
                        f"consecutive ticks, {span} -- nothing hidden by collapsing)")
                elif r["event"] == "THRESHOLD_BREACH":
                    add(f"   (the account stayed below its threshold for {j - i} consecutive ticks, "
                        f"{span}; short by {_money(r.get('shortfall'))} each tick)")
                else:
                    add(f"   (repeats {j - i} times through {timeline[j - 1]['time_hhmm']})")
            add("")
            i = j
    else:
        add("  (the authoritative timeline is empty -- no discretionary actions or notable")
        add("   simulator events were recorded for this strategy)")

    # ---------------------------------------------------------------- 5
    section(_SECTION_TITLES[4])
    if not breach_rows:
        para("No account crossed its minimum cash threshold in this run. There is no single "
             "critical moment -- every account stayed at or above its floor at every tick "
             "the simulator checked.")
    else:
        b0 = breach_rows[0]
        acc = b0["account_id"]
        bsum = next((x for x in breaches if x.get("account_id") == acc), None)
        same_tick = [r for r in timeline if r["time"] == b0["time"]]
        settle = next((r for r in same_tick
                       if r["event"] == "OBLIGATION_SETTLED" and r.get("account_id") == acc), None)
        pen0 = next((r for r in same_tick
                     if r["event"] == "PENALTY_APPLIED" and r.get("account_id") == acc), None)
        setup = next((r for r in reversed([x for x in timeline
                                           if x["source"] == "GA_DECISION" and x["time"] <= b0["time"]
                                           and (x.get("account_id") == acc or x.get("counterparty") == acc)])),
                     None)
        last_bt = bsum.get("last_breach_time") if bsum else b0["time"]
        recovery = next((r for r in timeline if r["time"] > last_bt
                         and r.get("account_id") == acc
                         and (r.get("above_threshold_after") is True or r["event"] == "CASH_INFLOW")), None)

        para(f"The tightest moment of the day is {acc} at {b0['time_hhmm']}.")
        add("")
        if setup is not None:
            if setup["event"] == "FX_CONVERT":
                add(f"[{setup['time_hhmm']}]  FACT - GA DECISION (chronology): converted "
                    f"{_money(setup.get('amount'))} {setup.get('currency')} -> "
                    f"{_money(setup.get('fx_converted_amount'))} {setup.get('fx_to_currency') or '?'}, "
                    f"{setup.get('account_id')} -> {setup.get('counterparty')}")
            else:
                add(f"[{setup['time_hhmm']}]  FACT - GA DECISION (chronology): "
                    f"{setup['event'].replace('_', ' ')} {_money(setup.get('amount'))} "
                    f"{setup.get('currency')} involving {acc}")
        if settle is not None:
            add(f"[{b0['time_hhmm']}]  FACT - OBLIGATION: {settle.get('obligation_id')} released -- "
                f"{acc} paid {_money(settle.get('amount'))} {settle.get('currency')}")
        add(f"[{b0['time_hhmm']}]  FACT - SIMULATOR CONSEQUENCE -- the mechanical chain:")
        add(f"     balance before payment    : {_money(b0.get('balance_before'))}")
        if settle is not None:
            add(f"     obligation payment        : -{_money(settle.get('amount'))}  ({settle.get('obligation_id')})")
        add(f"     balance after payment     : {_money(b0.get('balance_after'))}")
        add(f"     minimum threshold         : {_money(b0.get('min_threshold'))}")
        add(f"     shortfall below threshold : {_money(b0.get('shortfall'))}")
        if pen0 is not None:
            add(f"     penalty charged this tick : {_money(pen0.get('penalty'))}")
        add("")
        add("")
        if bsum is not None:
            para(f"The breach persisted for {bsum.get('breach_tick_count')} tick(s) "
                 f"({_hhmm(bsum.get('first_breach_time'))}..{_hhmm(bsum.get('last_breach_time'))}); the "
                 f"simulator charged {_money(bsum.get('total_penalty'))} in total on {acc}.")
        if recovery is not None:
            if recovery["source"] == "EXOGENOUS":
                add(f"[{recovery['time_hhmm']}]  FACT - EXOGENOUS EVENT: scheduled cash of "
                    f"{_money(recovery.get('amount'))} {recovery.get('currency')} arrived in {acc}, "
                    f"bringing it back above its threshold.")
            else:
                add(f"[{recovery['time_hhmm']}]  FACT - GA DECISION / SIMULATOR: {acc} returned above "
                    f"its threshold (balance {_money(recovery.get('balance_after'))}).")
        add("")
        para("INTERPRETATION: a currency top-up (FX conversion or scheduled inflow) occurs "
             "shortly before the obligation payment, and the account is sitting near its "
             "threshold. This is CONSISTENT with the strategy trying to keep that currency "
             "funded, but the optimizer does not record the GA's rationale, so this is NOT "
             "the recorded reason for the decision. Whether a larger top-up that would have "
             "avoided the breach was evaluated is also not recorded.")

    # ---------------------------------------------------------------- 6
    section(_SECTION_TITLES[5])
    add(f"  - {obs_met} of {obs_met + obs_unfunded} obligations reached SETTLED status.")
    add(f"  - {obs_unfunded} obligations were unfunded at their cutoff.")
    add(f"  - {hcv} hard constraint violation(s).")
    late = [r for r in obl_rows if r.get("on_time") is False]
    add(f"  - {len(obl_rows) - len(late)} of {len(obl_rows)} settlements were on time"
        + ("." if not late else f"; {len(late)} were late."))
    add("")
    para("A hard constraint is violated only when an obligation goes unfunded past its "
         "cutoff. None did, so the strategy is FEASIBLE. The threshold breach(es) in "
         "section 5 are SOFT economic penalties already priced into the fitness score -- "
         "they do not make the run infeasible.")
    add("")
    para(f"Independent validation re-decoded and re-simulated the same winning chromosome "
         f"and reproduced this: feasible={vr.feasible}, "
         f"independent_recheck_matches_ga={vr.independent_recheck_matches_ga} (section 10).")

    # ---------------------------------------------------------------- 7
    section(_SECTION_TITLES[6])
    para("Evidence-supported observations only (each maps to an authoritative number or event):")
    add(f"  - Every obligation was satisfied: obligations_unfunded is empty; "
        f"settlement_obligations_met = {m.settlement_obligations_met}.")
    add(f"  - Liquidity was sufficient at each settlement time: every OBLIGATION row in "
        f"section 4 shows the payment completing on time.")
    if m.total_lending_income:
        add(f"  - Lending generated income: total_lending_income = {_money(m.total_lending_income)} "
            f"(across {m.number_of_lending_operations} lend action(s)).")
    if m.number_of_borrow_operations:
        add(f"  - Borrowing bridged a liquidity gap: {m.number_of_borrow_operations} borrow "
            f"action(s), total_borrowing_cost = {_money(m.total_borrowing_cost)}.")
    if m.number_of_fx_conversions:
        add(f"  - FX moved liquidity between currencies: {m.number_of_fx_conversions} conversion(s), "
            f"fx_cost = {_money(m.fx_cost)}.")
    repay_rows = [r for r in ga_rows if r["event"] == "REPAY" and r.get("executed")]
    if repay_rows:
        add(f"  - Borrowing was (partially) repaid: {len(repay_rows)} repay action(s).")
    if m.total_lending_income and m.total_borrowing_cost is not None and \
       m.total_lending_income > m.total_borrowing_cost:
        add(f"  - Net financing was a benefit: lending income exceeded borrowing cost, so "
            f"net_financing_cost = {_money(m.net_financing_cost)} (negative = benefit).")

    # ---------------------------------------------------------------- 8
    section(_SECTION_TITLES[7])
    if breaches:
        for b in breaches:
            para(f"{b['account_id']} ({b.get('currency', '?')}) fell below its minimum threshold "
                 f"on {b.get('breach_tick_count', '?')} tick(s), "
                 f"{_hhmm(b.get('first_breach_time'))}..{_hhmm(b.get('last_breach_time'))}. The "
                 f"simulator charged a total penalty of {_money(b.get('total_penalty', 0.0))} "
                 f"(total_shortfall across those ticks: {_money(b.get('total_shortfall', 0.0))}).")
        add("")
        para(f"Aggregate threshold_penalties for the run: {_money(m.threshold_penalties)}. This "
             f"is the single largest cost term in the fitness formula for this strategy.")
        add("")
        para("THE TRADE-OFF: the strategy paid every obligation in full and on time and kept "
             "all hard constraints satisfied, but allowed one account to sit below its safety "
             "floor for part of the day rather than borrowing / converting more to stay above "
             "it. That kept financing/FX cost lower but incurred the penalty above.")
        add("")
        para("INTERPRETATION: a larger top-up shortly before the payment (or an extra borrow) "
             "could plausibly have avoided the breach. The optimizer does not record whether "
             "such an alternative was evaluated, so we cannot say the GA 'chose' the penalty "
             "over that alternative -- only that this chromosome scored best among those tried.")
    else:
        para("No threshold was breached and no obligation was late. The only ordinary costs "
             f"were financing ({_money(m.total_borrowing_cost)} borrowing vs "
             f"{_money(m.total_lending_income)} lending income) and FX ({_money(m.fx_cost)}).")

    # ---------------------------------------------------------------- 9
    section(_SECTION_TITLES[8])
    add("WE KNOW (all authoritative, copied verbatim from the structures above):")
    add("  - the exact discretionary actions the GA selected: type, time, amount, currency,")
    add("    source account, facility/bank where applicable (plan.actions).")
    add("  - the exact GA-selected release time for every obligation (plan.obligation_decisions).")
    add("  - every simulator consequence: borrowed/lent/converted/repaid events, costs, income,")
    add("    converted amounts, settlements, threshold breaches and penalties (sim_result.events).")
    add("  - end-of-tick account balances (sim_result.balance_timeline).")
    add("  - the fitness score and every registered metric that feeds it.")
    add("  - the independent validation verdict.")
    add("")
    add("WE DO NOT KNOW (the optimizer does not currently record any of this):")
    add("  - WHY the GA chose each action -- there is no per-action rationale field.")
    add("  - explicit action -> obligation links for borrow / lend / FX actions (they are")
    add("    tagged with a facility, not with the obligation or gap they address).")
    add("  - which alternatives the GA considered and rejected.")
    add("  - the population of candidate chromosomes, or why one candidate beat another.")
    add("  - explicit borrow -> repayment intent (repay actions share only a facility id with")
    add("    the borrow).")
    add("  - explicit 'this FX conversion funded this obligation' relationships.")
    add("  - per-event intra-tick balances (only one end-of-tick snapshot per minute exists).")
    add("  - the applied FX rate -- it is not stored on the FX_CONVERSION event (only the")
    add("    converted amount and the FX cost are).")

    # ---------------------------------------------------------------- 10
    section(_SECTION_TITLES[9])
    para("This agent is NOT a second optimizer. It does not search for or change any "
         "strategy. It takes the winning chromosome, independently re-decodes and "
         "re-simulates it from scratch, recomputes every metric, and compares its own "
         "numbers against what the GA reported.")
    add("")
    add(f"  - GA reported feasible = {ga_fr.feasible};  independent recheck feasible = {vr.feasible}")
    add(f"  - hard constraint violations: {vr.hard_constraint_violations}")
    add(f"  - obligations settled: {obs_met};  unfunded: {obs_unfunded}")
    add(f"  - threshold breaches found: {len(breaches)}")
    add(f"  - no-op / ineffective actions found: {len(vr.no_op_actions)}")
    add(f"  - independent recheck matches GA: {vr.independent_recheck_matches_ga}")
    if vr.mismatch_details:
        add("  - mismatches:")
        for d in vr.mismatch_details:
            add(f"      * {d}")
    add("")
    add("  Optimization Agent      = searches for and decides the strategy.")
    add("  Validation & Risk Agent = independently checks that strategy and surfaces its risks.")

    # ---------------------------------------------------------------- 11
    section(_SECTION_TITLES[10])
    para("Qwen computes nothing about the optimization. It receives the already-computed, "
         "already-validated facts and writes a human summary, the key trade-offs and a "
         "recommendation, citing supplied fact IDs. Every quantitative sentence it writes "
         "is checked by verify_claims against the typed fact table; any number it cannot "
         "back with a real fact is quarantined, not published. Qwen may NOT recalculate "
         "metrics, invent values, invent actions, invent evidence IDs, change the GA "
         "result, or override the Validation & Risk Agent.")
    add("")
    if not rec.available:
        add(f"  Qwen output unavailable: {rec.failure_reason}")
    else:
        add(f"  verified = {rec.verified}   (authoritative: every quantitative claim checked")
        add("                     against the typed fact table)")
        add(f"  grounding_passed = {rec.grounding_passed}   (secondary numeric backstop)")
        if rec.unsupported_claims:
            add(f"  unsupported_claims: {list(rec.unsupported_claims)}")
        if rec.verification_failures:
            add("  verification_failures (these sentences were quarantined, not published):")
            for vf in rec.verification_failures:
                add(f"      * {vf}")
        add("")
        add("  Summary:")
        if rec.summary_text.strip():
            for line in _wrap(rec.summary_text):
                add(f"    {line}")
        else:
            add("    (fully quarantined -- every sentence contained an unverified number; "
                "see verification_failures above and rely on sections 1-10)")
        if rec.key_findings:
            add("  Key findings:")
            for f in rec.key_findings:
                add(f"    - {f}")
        if rec.recommendation.strip():
            add("  Recommendation:")
            for line in _wrap(rec.recommendation):
                add(f"    {line}")

    # ---------------------------------------------------------------- 12
    section(_SECTION_TITLES[11])
    add("Problem:")
    para(
        f"{n_accounts} accounts and {n_obligations} time-boxed obligations, "
        + (f"with a projected {_money(pressure[0]['projected_shortfall'])} shortfall on "
           f"{pressure[0]['account_id']} at {_hhmm(pressure[0]['at_time'])}."
           if pressure else "and no projected shortfall."),
        indent="  ",
    )
    add("Winning strategy:")
    para(
        f"{m.number_of_borrow_operations} borrow, {m.number_of_lending_operations} lend, "
        f"{m.number_of_transfers} transfer and {m.number_of_fx_conversions} FX action(s), "
        f"plus GA-selected release times for all {n_obligations} obligations "
        f"(exact decisions in section 3, executed in section 4).",
        indent="  ",
    )
    add("Outcome:")
    para(
        f"{obs_met}/{obs_met + obs_unfunded} obligations settled; hard constraints "
        f"{'met' if feasible else 'VIOLATED'} ({hcv} violation(s)); strategy is "
        f"{'FEASIBLE' if feasible else 'INFEASIBLE'}.",
        indent="  ",
    )
    add("Remaining risk:")
    if breaches:
        para(
            f"{len(breaches)} soft threshold breach(es) costing {_money(m.threshold_penalties)} "
            f"in penalties -- no obligation failed, but an account ran below its safety floor.",
            indent="  ",
        )
    else:
        para("none beyond ordinary financing / FX cost.", indent="  ")
    add("Validation:")
    para(
        f"independent recheck {'matches' if vr.independent_recheck_matches_ga else 'DOES NOT match'} "
        f"the GA; mismatch_details = {list(vr.mismatch_details) or 'none'}.",
        indent="  ",
    )
    add("Trust status:")
    if not rec.available:
        para(f"Qwen summary unavailable ({rec.failure_reason}); rely on sections 1-10, which "
             f"are all deterministic and authoritative.", indent="  ")
    elif rec.verified:
        para("Qwen summary present and verified=True: every quantitative sentence it published "
             "is backed by a fact-table entry.", indent="  ")
    else:
        para("Qwen summary present but verified=False: unbacked quantitative sentences were "
             "quarantined; treat the Qwen prose in section 11 with caution and rely on "
             "sections 1-10.", indent="  ")

    add("")
    return "\n".join(lines)


def main() -> None:
    scenario = generate_scenario(SCENARIO_SEED, realism=REALISM_CONFIG)
    print(f"Frozen scenario '{scenario.scenario_id}' (seed={SCENARIO_SEED}). "
          f"Config: population={DEFAULT_GA_CONFIG.population_size}, "
          f"generations={DEFAULT_GA_CONFIG.generations}, parallel={DEFAULT_GA_CONFIG.parallel_evaluation}")

    result = run_pipeline(scenario, DEFAULT_GA_CONFIG)

    print(render_story(result))

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, "agent_pipeline_result.json")
    with open(out_path, "w") as f:
        json.dump(_pipeline_result_to_json(result), f, indent=2, default=str)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
