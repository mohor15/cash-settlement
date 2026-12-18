"""Explanation & Recommendation Agent (Phase 4/5): the ONLY place an LLM (Qwen, via
src/agents/llm_client.py) is called anywhere in this codebase.

Strict boundaries enforced by this module's design, not just its docstring:
  - Qwen NEVER receives a live MarketScenario or Chromosome -- only the plain-data
    ScenarioBrief/ValidationReport contracts, a typed fact table extracted from
    SimulationMetrics + ValidationReport, and plain text bullets already produced by
    src/analytics/narrative.py's existing, grounded, event-log-derived functions.
  - Qwen NEVER determines feasibility, selects a chromosome, or modifies a strategy --
    it only narrates facts Python already computed and validated.
  - Every quantitative claim Qwen makes is checked against the typed fact table by
    `verify_claims` (the authoritative check) before being trusted; unverifiable
    quantitative prose is quarantined into `verification_failures`, never silently
    published as a trusted recommendation. `ground_text` is kept as a cheap secondary
    numeric backstop only.
  - Any failure (missing configuration, timeout, malformed response) degrades to an
    explicit RecommendationReport(available=False, ...) -- it never raises out of
    `explain()`, and it never touches GAResult or ValidationReport, which are already
    computed and independent of this module.

CONTEXT SIZE (Phase 6b): a controlled experiment showed qwen3:8b follows the fact-id
contract perfectly on a small prompt but fabricates event/evidence ids ("ob_usd_1",
"acc_a_usd_penalty_08_00", "fact_1") when handed the old ~16 KB nested-JSON context --
especially its chronological action timeline. So Qwen is now given only a COMPACT
sectioned "narrator context": scenario/outcome counts, the typed FACT TABLE / BREACH
FACTS (the only things it may cite), a couple of risk-flag account names, and two
authoritative notes. It no longer receives raw account/obligation structures, the
action timeline, or any narrative prose. The deterministic pipeline is untouched --
narrative.py still exists and is still used by validation_risk_agent.py; `explain()`
simply stops forwarding its output to the LLM (and stops the redundant 3rd simulation
pass it needed for that).
"""

import json
import math
import re
from dataclasses import dataclass
from typing import Optional

from src.agents.contracts import RecommendationReport, ScenarioBrief, ValidationReport
from src.agents.llm_client import QwenClient, get_default_client
from src.analytics.strategy_timeline import compact_timeline_rows
from src.data.schemas import GAConfig, MarketScenario
from src.optimization.ga_engine import GAResult

SYSTEM_PROMPT = """You are the explanation/narrative agent for a deterministic \
cash-settlement optimizer. Your ONLY job is to summarize the supplied deterministic \
results in prose. The Python system already did all optimization, simulation and \
validation; you add nothing to it.

You MUST NOT calculate, derive, infer, combine, or invent any numerical value. Every \
number you write must be one supplied fact value used with that fact's own meaning. Do \
not invent trades, accounts, obligations, events, or risks that are not in the supplied \
facts. If you would need a number that is not supplied, say it is unavailable.

Feasibility is authoritative: treat `feasible` and `hard_constraint_violations` exactly \
as given and never reinterpret them. A threshold breach is a soft cost already priced \
into the result -- it does NOT make the run infeasible. Explain hard constraints and \
soft costs separately.

Respond with ONLY one JSON object, nothing else:
{"summary_text": "2-4 sentences", "key_findings": ["..."], "risk_notes": ["..."], \
"recommendation": "short paragraph", "claims": []}

Prefer a mostly qualitative explanation -- writing NO numbers and returning \
"claims": [] is completely acceptable and often best.

STRATEGY TIMELINE. The context includes a STRATEGY TIMELINE: the winning strategy's \
real decoded actions and their simulator consequences, already in chronological order. \
Use it to tell a short cause -> action -> consequence story (first ... then ... next \
... finally ...). Narrate ONLY rows that are present; do NOT add, drop, reorder, or \
rename any account, bank, currency, event or step, and do NOT write clock times or \
per-action amounts as digits -- those are in the deterministic report, not your \
summary. If a row's context/reason is "not recorded", say the reason is not recorded \
rather than guessing one. Any dollar or count figure you state still needs a FACT \
TABLE / BREACH FACTS claim, exactly as below.

CLAIMS. Add exactly one "claims" entry for -- and only for -- each sentence that \
contains a digit. A sentence with no digit gets no claim. Each entry:
{"text": "<the exact sentence>", "fact_ids": ["<ONE fact_id, copied \
character-for-character from the FACT TABLE or BREACH FACTS>"], "value": <the number as \
you wrote it>, "unit": "<that fact's unit_kind: currency|ratio|count|score>", \
"currency": "<that fact's currency: a code, or null>", "scale": \
"absolute|thousands|millions|billions"}
  - fact_ids MUST be copied from the supplied FACT TABLE / BREACH FACTS. NEVER invent \
ids ("fact_1", "ob_usd_1", "fx_conversion", event ids, timestamps). One id per claim.
  - "value" and "scale" must agree with the fact's value. If the fact value is \
225510.96 you may write either value=225510.96 with scale="absolute", OR value=225.5 \
with scale="thousands" -- both mean 225510.96. NEVER value=225510.96 with \
scale="thousands".
  - If no fact value equals your number, remove the number from your text. Do not guess.
  - Never use "claims" to rate/score/grade the strategy. "value" is never a 0-100 \
rating. unit "score" is only for the literal best_fitness number.

Examples (ids are real; pair value+scale consistently as shown):
  "All 5 obligations settled within their windows." -> {"fact_ids": \
["obligations_met_count"], "value": 5, "unit": "count", "currency": null, "scale": \
"absolute"}
  "Net financing was a net gain of about $165,511." -> {"fact_ids": \
["net_financing_cost"], "value": -165511, "unit": "currency", "currency": null, \
"scale": "absolute"}
  "The account breached its threshold on 2 ticks." -> {"fact_ids": \
["breach.acc_a_usd.breach_tick_count"], "value": 2, "unit": "count", "currency": null, \
"scale": "absolute"}
"""


# --------------------------------------------------------------------------- #
# Typed fact table -- fact_id -> {value, unit_kind, currency, scale, meaning, deny_terms}
# --------------------------------------------------------------------------- #

# unit_kind vocabulary. "currency" = a money amount; "ratio" = a 0-1 fraction (may be
# phrased as a percentage); "count" = an integer tally; "score" = the GA's internal
# fitness number (not money).
_UNIT_KINDS = ("currency", "ratio", "count", "score")

# SimulationMetrics headline fields are summed across accounts WITHOUT FX conversion, so
# no single currency code applies -- currency is None ("mixed") for every one of them.
_MIXED = None

# (fact_id, SimulationMetrics attr or None for fitness, unit_kind, currency, meaning,
#  deny_terms). deny_terms is a tiny, explicit lexicon of words whose presence in a
#  claim's text flatly contradicts that fact's meaning -- NOT a general semantic model.
_METRIC_FACT_SPECS = (
    ("best_fitness", None, "score", None,
     "GA internal fitness score, not a dollar amount.", ()),
    ("total_lending_income", "total_lending_income", "currency", _MIXED,
     "Interest income earned from lending idle cash (summed across accounts, not FX-converted).", ()),
    ("total_borrowing_cost", "total_borrowing_cost", "currency", _MIXED,
     "Interest cost paid for borrowing (summed across accounts, not FX-converted).", ()),
    ("net_financing_cost", "net_financing_cost", "currency", _MIXED,
     "borrowing_cost minus lending_income; negative means net income. Reference this fact "
     "directly instead of subtracting the two.", ()),
    ("threshold_penalties", "threshold_penalties", "currency", _MIXED,
     "Total penalty dollars from threshold breaches. NOT the minimum_cash_buffer balance gap.",
     ("shortfall", "buffer", "gap")),
    ("transfer_cost", "transfer_cost", "currency", _MIXED,
     "Cost of inter-account transfers.", ()),
    ("fx_cost", "fx_cost", "currency", _MIXED,
     "Cost of FX conversions.", ()),
    ("liquidity_shortfall", "liquidity_shortfall", "currency", _MIXED,
     "Aggregate liquidity shortfall.", ()),
    ("minimum_cash_buffer", "minimum_cash_buffer", "currency", _MIXED,
     "Worst intraday (balance - threshold) for any account. A balance gap, NOT a penalty "
     "or fee -- see threshold_penalties.", ("penalty", "fine", "fee")),
    ("peak_cash_usage", "peak_cash_usage", "currency", _MIXED,
     "Peak external borrowing outstanding at any point. Not an interest or borrowing cost.",
     ("borrowing cost", "interest")),
    ("idle_cash", "idle_cash", "currency", _MIXED,
     "Unused, non-interest-earning cash at end of run.", ()),
    ("final_cash_position", "final_cash_position", "currency", _MIXED,
     "Aggregate cash position at end of run.", ()),
    ("cash_utilization", "cash_utilization", "ratio", None,
     "Fraction of cash actively lent out vs idle (0-1; may be phrased as a percentage).", ()),
    ("liquidity_ratio", "liquidity_ratio", "ratio", None,
     "Average of (balance / threshold) across accounts.", ()),
    ("number_of_borrow_operations", "number_of_borrow_operations", "count", None,
     "BORROW actions executed.", ()),
    ("number_of_lending_operations", "number_of_lending_operations", "count", None,
     "LEND actions executed.", ()),
    ("number_of_transfers", "number_of_transfers", "count", None,
     "TRANSFER actions executed.", ()),
    ("number_of_fx_conversions", "number_of_fx_conversions", "count", None,
     "FX_CONVERT actions executed.", ()),
    ("number_of_rejected_actions", "number_of_rejected_actions", "count", None,
     "Decoded actions with no economic effect (no-ops).", ()),
    ("settlement_obligations_met", "settlement_obligations_met", "count", None,
     "Settlement obligations completed within their windows.", ()),
)


def _fact_entry(value, unit_kind: str, currency=None, meaning: str = "", deny_terms=()) -> dict:
    return {
        "value": float(value),
        "unit_kind": unit_kind,
        "currency": currency,
        "scale": "absolute",  # every registered fact is an absolute value for now
        "meaning": meaning,
        "deny_terms": tuple(deny_terms),
    }


def _build_fact_table(ga_fitness_result, validation_report: ValidationReport) -> dict:
    """The ONE authoritative fact table handed to Qwen and to `verify_claims`. Every
    entry is a plain dict with a stable fact_id key and value/unit_kind/currency/scale/
    meaning/deny_terms metadata. Nothing here is computed -- values are copied straight
    out of the already-validated SimulationMetrics and ValidationReport."""

    metrics = ga_fitness_result.metrics
    table: dict = {}

    for fact_id, attr, unit_kind, currency, meaning, deny_terms in _METRIC_FACT_SPECS:
        value = ga_fitness_result.fitness if attr is None else getattr(metrics, attr)
        table[fact_id] = _fact_entry(value, unit_kind, currency, meaning, deny_terms)

    # Collection-count facts -- structural facts about the deterministic ValidationReport,
    # so e.g. "all 5 obligations were settled" can be verified structurally (Gate 10).
    table["obligations_met_count"] = _fact_entry(
        len(validation_report.obligations_met), "count", None,
        "Number of obligations settled within their windows.")
    table["obligations_unfunded_count"] = _fact_entry(
        len(validation_report.obligations_unfunded), "count", None,
        "Number of obligations still unfunded at cutoff.")
    table["threshold_breach_count"] = _fact_entry(
        len(validation_report.threshold_breaches), "count", None,
        "Number of accounts that breached a minimum threshold.")
    table["no_op_action_count"] = _fact_entry(
        len(validation_report.no_op_actions), "count", None,
        "Number of decoded actions with no economic effect.")

    # Per-breach facts, flattened to first-class fact_ids from the existing deterministic
    # ValidationReport.threshold_breaches dicts (see validation_risk_agent._breach_to_dict).
    # A single breached account has a single concrete currency.
    for breach in validation_report.threshold_breaches:
        acc = breach.get("account_id")
        if not acc:
            continue
        ccy = breach.get("currency")
        table[f"breach.{acc}.total_penalty"] = _fact_entry(
            breach.get("total_penalty", 0.0), "currency", ccy,
            f"{acc}: total penalty dollars from its threshold breaches "
            f"(account-level aggregate of PENALTY_APPLIED events).",
            ("shortfall", "buffer", "gap"))
        table[f"breach.{acc}.total_shortfall"] = _fact_entry(
            breach.get("total_shortfall", 0.0), "currency", ccy,
            f"{acc}: total dollars below threshold across its breach ticks. A shortfall "
            f"amount, NOT a penalty.",
            ("penalty", "fine", "fee"))
        table[f"breach.{acc}.breach_tick_count"] = _fact_entry(
            breach.get("breach_tick_count", 0), "count", None,
            f"{acc}: number of simulation ticks it was below its threshold.")
        if "first_breach_time" in breach:
            table[f"breach.{acc}.first_breach_time"] = _fact_entry(
                breach["first_breach_time"], "count", None,
                f"{acc}: first tick (minutes into the day) it breached.")
        if "last_breach_time" in breach:
            table[f"breach.{acc}.last_breach_time"] = _fact_entry(
                breach["last_breach_time"], "count", None,
                f"{acc}: last tick (minutes into the day) it breached.")

    return table


def _fact_table_for_prompt(table: dict) -> dict:
    """Prompt-facing view of the fact table -- drops the internal deny_terms lexicon,
    keeps everything Qwen needs to pick the right fact_id/unit/scale/currency."""

    return {
        fact_id: {
            "value": f["value"],
            "unit_kind": f["unit_kind"],
            "currency": f["currency"],
            "scale": f["scale"],
            "meaning": f["meaning"],
        }
        for fact_id, f in table.items()
    }


# --------------------------------------------------------------------------- #
# Context construction -- plain data only, ever
# --------------------------------------------------------------------------- #


_FEASIBILITY_NOTE = ("feasible is true if and only if hard_constraint_violations == 0. "
                     "This is authoritative and must never be reinterpreted.")
_SOFT_COST_NOTE = ("Threshold breaches are soft costs already priced into fitness -- they do "
                   "NOT make the run infeasible. A breach.<acct>.total_penalty is that account's "
                   "total across all its breach ticks combined, never a per-tick amount.")


def _build_explanation_context(
    scenario_brief: ScenarioBrief,
    ga_result: GAResult,
    validation_report: ValidationReport,
    strategy_bullets=(),
    timeline_bullets=(),
    fact_table: Optional[dict] = None,
) -> dict:
    """The COMPACT "narrator context" handed to Qwen. Every value traces to
    ScenarioBrief, ValidationReport or the typed fact table -- all already plain data, no
    live scenario/chromosome object read here.

    `strategy_bullets` / `timeline_bullets` are accepted (defaulted) only so older
    callers/tests that pass them positionally keep working: they are DELIBERATELY NOT
    forwarded to Qwen. The detailed action timeline and narrative prose were what led
    qwen3:8b to fabricate event/evidence ids, and they are redundant with the structured
    facts below. `fact_table` is built here if not supplied."""

    ga_fr = ga_result.best_fitness_result
    if fact_table is None:
        fact_table = _build_fact_table(ga_fr, validation_report)

    prompt_facts = _fact_table_for_prompt(fact_table)
    facts = {fid: f for fid, f in prompt_facts.items() if not fid.startswith("breach.")}
    breach_facts = {fid: f for fid, f in prompt_facts.items() if fid.startswith("breach.")}
    m = ga_fr.metrics

    return {
        "scenario": {
            "scenario_id": scenario_brief.scenario_id,
            "accounts": len(scenario_brief.accounts_summary),
            "obligations": len(scenario_brief.obligations_summary),
            "projected_pressure_points": len(scenario_brief.projected_pressure_points),
        },
        "outcome": {
            "feasible": validation_report.feasible,
            "hard_constraint_violations": validation_report.hard_constraint_violations,
            "cutoff_violations": m.cutoff_violations,
            "unfunded_obligations": m.unfunded_obligations,
            "settlement_obligations_met": m.settlement_obligations_met,
            "obligations_unfunded_ids": list(validation_report.obligations_unfunded),
            "independent_recheck_matches_ga": validation_report.independent_recheck_matches_ga,
            "mismatch_details": list(validation_report.mismatch_details),
        },
        "facts": facts,
        "breach_facts": breach_facts,
        "risk_flags": {
            "threshold_breach_accounts": sorted(
                {b["account_id"] for b in validation_report.threshold_breaches if b.get("account_id")}
            ),
            "cumulative_drain_flagged_accounts": sorted(
                {c["account_id"] for c in validation_report.cumulative_mechanism_flagged if c.get("account_id")}
            ),
        },
        # Ordered, digit-free projection of the winning strategy's real decoded actions +
        # simulator consequences (ValidationReport.strategy_timeline). Qwen narrates its
        # ORDER and CAUSALITY; it carries no times/amounts to echo, so verify_claims and
        # its coverage gate stay exactly as they were.
        "strategy_timeline": list(compact_timeline_rows(validation_report.strategy_timeline)),
        "notes": {"feasibility": _FEASIBILITY_NOTE, "breaches_are_soft": _SOFT_COST_NOTE},
    }


def _assert_plain(obj, _path="context") -> None:
    """Preserves the old json.dumps(without default=str) guarantee: raise loudly if any
    live domain object ever leaks into the narrator context, rather than silently
    stringifying its repr into an LLM prompt."""

    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_plain(v, f"{_path}.{k}")
        return
    if isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _assert_plain(v, f"{_path}[{i}]")
        return
    raise TypeError(f"non-plain value in narrator context at {_path}: {type(obj).__name__}")


def _fact_row(fact_id: str, f: dict) -> str:
    cur = f["currency"] if f["currency"] is not None else "null"
    return f"{fact_id} | {f['value']} | {f['unit_kind']} | {cur} | {f['scale']} | {f['meaning']}"


def _build_user_prompt(context: dict) -> str:
    """Renders the compact context as a flat, sectioned plain-text prompt (~6 KB vs the
    old ~16 KB nested-JSON blob). No raw account/obligation structures, no action
    timeline, no narrative prose -- only what a narrator needs plus the exact fact rows
    it is allowed to cite."""

    _assert_plain(context)
    s, o = context["scenario"], context["outcome"]
    lines = [
        "SCENARIO",
        f"scenario_id={s['scenario_id']}",
        f"accounts={s['accounts']}",
        f"obligations={s['obligations']}",
        f"projected_pressure_points={s['projected_pressure_points']}",
        "",
        "OUTCOME",
        f"feasible={str(o['feasible']).lower()}",
        f"hard_constraint_violations={o['hard_constraint_violations']}",
        f"cutoff_violations={o['cutoff_violations']}",
        f"unfunded_obligations={o['unfunded_obligations']}",
        f"settlement_obligations_met={o['settlement_obligations_met']}",
        f"independent_recheck_matches_ga={str(o['independent_recheck_matches_ga']).lower()}",
    ]
    if o["obligations_unfunded_ids"]:
        lines.append("obligations_unfunded_ids=" + ",".join(o["obligations_unfunded_ids"]))
    if o["mismatch_details"]:
        lines.append("mismatch_details=" + " | ".join(o["mismatch_details"]))

    lines += ["", "FACT TABLE  (fact_id | value | unit_kind | currency | scale | meaning)"]
    lines += [_fact_row(fid, f) for fid, f in context["facts"].items()]

    lines += ["", "BREACH FACTS  (same columns; '(none)' if no account breached a threshold)"]
    if context["breach_facts"]:
        lines += [_fact_row(fid, f) for fid, f in context["breach_facts"].items()]
    else:
        lines.append("(none)")

    rf = context["risk_flags"]
    lines += [
        "",
        "RISK FLAGS",
        "threshold_breach_accounts=" + (",".join(rf["threshold_breach_accounts"]) or "(none)"),
        "cumulative_drain_flagged_accounts=" + (",".join(rf["cumulative_drain_flagged_accounts"]) or "(none)"),
    ]

    timeline = context.get("strategy_timeline") or []
    lines += [
        "",
        "STRATEGY TIMELINE  (the winning strategy's real decoded actions and their",
        "simulator consequences, already in chronological order --",
        "source | event | account | counterparty | currency | result)",
    ]
    if timeline:
        for r in timeline:
            lines.append(" | ".join((
                r["source"], r["event"], r["account"] or "-", r["counterparty"] or "-",
                r["currency"] or "-", r["result"] or "-",
            )))
    else:
        lines.append("(no discretionary actions or notable events were recorded)")

    lines += ["", "NOTES"]
    lines += [f"- {v}" for v in context["notes"].values()]
    lines += [
        "",
        "OUTPUT",
        "Return ONLY the required JSON object. Cite fact_ids only from FACT TABLE / BREACH "
        "FACTS above. Use \"claims\": [] if you state no numbers.",
    ]
    return "\n".join(lines)


def _facts_used_labels(context: dict) -> tuple:
    """Flat 'path=value' labels for every SCALAR fact in the context -- an audit trail
    of what was actually supplied, not a re-derivation of anything."""

    labels = []

    def walk(prefix, obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                walk(f"{prefix}.{k}" if prefix else k, v)
        elif isinstance(obj, (list, tuple)):
            return  # lists of dicts (obligations, breaches, ...) are too verbose to label individually
        else:
            labels.append(f"{prefix}={obj}")

    walk("", context)
    return tuple(labels)


# --------------------------------------------------------------------------- #
# ground_text: cheap SECONDARY numeric backstop (verify_claims is the authority)
# --------------------------------------------------------------------------- #

_NUMBER_TOKEN_RE = re.compile(
    r"[-+]?\$?\d[\d,]*(?:\.\d+)?(?:\s*(?:million|mil|billion|bn|thousand|k))?%?",
    re.IGNORECASE,
)
_WORD_MULTIPLIERS = {"million": 1e6, "mil": 1e6, "billion": 1e9, "bn": 1e9, "thousand": 1e3, "k": 1e3}


def _normalize_token(token: str) -> Optional[tuple]:
    """Returns (value, is_percentage), or None if `token` isn't a genuine numeric
    claim (e.g. stray punctuation the regex matched loosely)."""

    text = token.strip()
    if not any(ch.isdigit() for ch in text):
        return None
    is_percentage = text.endswith("%")
    body = text[:-1].strip() if is_percentage else text

    multiplier = 1.0
    lowered = body.lower()
    for word, mult in sorted(_WORD_MULTIPLIERS.items(), key=lambda kv: -len(kv[0])):
        if lowered.endswith(word):
            multiplier = mult
            body = body[: -len(word)]
            break

    numeric_part = body.replace("$", "").replace(",", "").strip()
    if numeric_part in ("", "-", "+", "."):
        return None
    try:
        value = float(numeric_part) * multiplier
    except ValueError:
        return None
    return value, is_percentage


def _extract_numbers(text: str) -> list:
    results = []
    for match in _NUMBER_TOKEN_RE.finditer(text):
        normalized = _normalize_token(match.group(0))
        if normalized is not None:
            results.append((match.group(0), normalized[0], normalized[1]))
    return results


def _collect_fact_values(obj) -> set:
    """Collects every numeric fact groundable against `obj`: every scalar number found
    anywhere in it, PLUS the length of every list/tuple found anywhere in it. Deliberately
    limited to counts of collections ALREADY present; it never derives a new number by
    combining facts (no sums, products, differences)."""

    values = set()
    if isinstance(obj, bool):
        return values  # bool is an int subclass in Python; True/False aren't numeric facts
    if isinstance(obj, (int, float)):
        values.add(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            values |= _collect_fact_values(v)
    elif isinstance(obj, (list, tuple)):
        values.add(float(len(obj)))
        for v in obj:
            values |= _collect_fact_values(v)
    return values


def _is_grounded(value: float, is_percentage: bool, fact_values: set, rel_tol: float = 0.01, abs_tol: float = 0.5) -> bool:
    candidates = fact_values
    if is_percentage:
        candidates = fact_values | {f * 100 for f in fact_values if 0.0 <= f <= 1.0}
    return any(math.isclose(value, f, rel_tol=rel_tol, abs_tol=abs_tol) for f in candidates)


def ground_text(text: str, context: dict) -> tuple:
    """Lightweight, auditable NUMERIC backstop -- NOT the authority (see `verify_claims`).
    Extracts numeric tokens from `text` and flags any that cannot be matched (within
    formatting tolerance) to either a scalar value or a supplied collection length
    anywhere in `context`. Purely numeric: a claim whose number happens to equal some
    OTHER, unrelated fact's value still passes here. Returns
    (grounding_passed, unsupported_claims)."""

    fact_values = _collect_fact_values(context)
    unsupported = []
    for token, value, is_pct in _extract_numbers(text):
        if not _is_grounded(value, is_pct, fact_values):
            unsupported.append(token.strip())
    unique_unsupported = tuple(dict.fromkeys(unsupported))  # de-dup, preserve first-seen order
    return len(unique_unsupported) == 0, unique_unsupported


def _verify_fact_references(cited_facts: tuple, metric_facts: dict) -> tuple:
    """Backward-compatible check for the legacy optional "cited_facts" array: for every
    (fact_id, claimed_value) volunteered there, confirms fact_id exists in `metric_facts`
    and its value matches. Retained for continuity; `verify_claims` is the authority now.
    Empty/omitted cited_facts -> no mismatches."""

    mismatches = []
    for entry in cited_facts:
        if not isinstance(entry, dict):
            continue
        fact_id = entry.get("fact_id")
        claimed_value = entry.get("value")
        if fact_id is None or claimed_value is None:
            continue
        if fact_id not in metric_facts:
            mismatches.append(f'cited unknown fact_id "{fact_id}" (value claimed: {claimed_value})')
            continue
        true_value = metric_facts[fact_id]["value"]
        try:
            matches = math.isclose(float(claimed_value), float(true_value), rel_tol=0.01, abs_tol=0.5)
        except (TypeError, ValueError):
            matches = False
        if not matches:
            mismatches.append(f'fact_id "{fact_id}" claimed as {claimed_value}, but its actual value is {true_value}')
    return tuple(mismatches)


# --------------------------------------------------------------------------- #
# verify_claims: AUTHORITATIVE structured quantitative provenance check
# --------------------------------------------------------------------------- #

_SCALE_MULTIPLIER = {"absolute": 1.0, "thousands": 1e3, "millions": 1e6, "billions": 1e9}
_NUM_REL_TOL = 0.01
_NUM_ABS_TOL = 0.5
_ALLOWED_MIXED_CURRENCY_TOKENS = ("", "MIXED", "NONE", "N/A")


@dataclass(frozen=True)
class ClaimVerificationResult:
    """Result of `verify_claims`.

      - verified: True only if every claim passed gates 1-7 AND every numeric token in
        the prose is backed by a passing claim / a registered count fact / a bare year
        (gates 8 & 10).
      - failures: human-readable, gate-labelled reasons (one per problem).
      - uncovered: ((token, value), ...) prose numbers with nothing to back them --
        used by explain() to quarantine the sentences that contain them.
      - covered_values: the signed fact value AND the scale-applied claimed value of
        every claim that passed gates 1-7. explain() uses this to reconcile the
        secondary `ground_text` backstop: a prose number whose MAGNITUDE matches one of
        these (e.g. "net financing INCOME of $X" written for net_financing_cost = -X) is
        grounded, because Gate 3 -- which IS sign-aware -- already validated it at the
        claim level. Nothing here is used to compute `verified`.
    """

    verified: bool
    failures: tuple
    uncovered: tuple
    covered_values: frozenset = frozenset()


def _claim_schema_error(claim) -> Optional[str]:
    """Gate 1: structural validation of a single claim entry."""

    if not isinstance(claim, dict):
        return "claim entry is not a JSON object"
    text = claim.get("text")
    if not isinstance(text, str) or not text.strip():
        return "claim is missing a non-empty 'text'"
    fact_ids = claim.get("fact_ids")
    if (not isinstance(fact_ids, (list, tuple)) or not fact_ids
            or not all(isinstance(f, str) and f for f in fact_ids)):
        return f"claim {text!r} has no non-empty string 'fact_ids'"
    value = claim.get("value")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return f"claim {text!r} has no numeric 'value'"
    unit = claim.get("unit")
    if unit not in _UNIT_KINDS:
        return f"claim {text!r} has invalid 'unit' {unit!r} (expected one of {_UNIT_KINDS})"
    scale = claim.get("scale")
    if scale not in _SCALE_MULTIPLIER:
        return f"claim {text!r} has invalid 'scale' {scale!r}"
    if unit == "currency" and "currency" not in claim:
        return f"claim {text!r} is unit=currency but omits the 'currency' key"
    return None


def _claim_candidate_values(claim: dict) -> list:
    """The absolute value(s) a claim asserts. For ratios we also accept a percentage
    rendering (value/100), since a 0-1 ratio fact is legitimately phrased as e.g. 99%."""

    absolute = float(claim["value"]) * _SCALE_MULTIPLIER[claim["scale"]]
    candidates = [absolute]
    if claim["unit"] == "ratio" and abs(absolute) > 1.5:
        candidates.append(absolute / 100.0)
    return candidates


def _match_claim_to_single_fact(claim: dict, fact_table: dict):
    """Gate 3 + Gate 9: the claimed value must equal exactly ONE referenced registered
    fact (after scale). Facts are never summed/subtracted. Returns (fact_id, fact) or
    (None, None)."""

    candidates = _claim_candidate_values(claim)
    for fact_id in claim["fact_ids"]:
        fact = fact_table.get(fact_id)
        if fact is None:
            continue
        for cand in candidates:
            if math.isclose(cand, fact["value"], rel_tol=_NUM_REL_TOL, abs_tol=_NUM_ABS_TOL):
                return fact_id, fact
    return None, None


def _count_fact_values(fact_table: dict) -> list:
    return [f["value"] for f in fact_table.values() if f["unit_kind"] == "count"]


def verify_claims(claims, prose_concat: str, fact_table: dict) -> ClaimVerificationResult:
    """AUTHORITATIVE deterministic verification of Qwen's quantitative output.

    `claims` is the parsed "claims" array (None if the key was absent -> fail closed for
    quantitative output), `prose_concat` is all published prose joined, `fact_table` is
    the typed fact table from `_build_fact_table` (dicts including deny_terms).

    No arithmetic is evaluated and no numeric tolerance is loosened: a claim is accepted
    only if its stated value matches a single registered fact.
    """

    failures: list = []
    passing: list = []  # (claim, fact_id, fact)

    if claims is None:
        failures.append(
            "response has no 'claims' array: quantitative output cannot be verified (failing closed)"
        )

    for claim in (claims or ()):
        schema_err = _claim_schema_error(claim)
        if schema_err:
            failures.append(f"Gate 1 (schema): {schema_err}")
            continue

        text = claim["text"]

        unknown = [f for f in claim["fact_ids"] if f not in fact_table]
        if unknown:
            failures.append(f"Gate 2 (fact existence): claim {text!r} references unknown fact_id(s) {unknown}")
            continue

        fact_id, fact = _match_claim_to_single_fact(claim, fact_table)
        if fact is None:
            failures.append(
                f"Gate 3 (numeric match): claim {text!r} value {claim['value']} (scale "
                f"{claim['scale']}) matches no single referenced fact {list(claim['fact_ids'])} "
                f"-- arithmetic-derived or fabricated values are rejected"
            )
            continue

        if claim["unit"] != fact["unit_kind"]:
            failures.append(
                f"Gate 4 (unit): claim {text!r} says unit={claim['unit']!r} but fact "
                f"{fact_id!r} is {fact['unit_kind']!r}"
            )
            continue

        claim_ccy = (claim.get("currency") or "").strip().upper()
        fact_ccy = fact["currency"]
        if fact_ccy:
            if claim_ccy != fact_ccy.upper():
                failures.append(
                    f"Gate 5 (currency): claim {text!r} says currency={claim_ccy or 'none'!r} "
                    f"but fact {fact_id!r} is {fact_ccy!r}"
                )
                continue
        elif claim_ccy not in _ALLOWED_MIXED_CURRENCY_TOKENS:
            failures.append(
                f"Gate 5 (currency): claim {text!r} asserts currency={claim_ccy!r} but fact "
                f"{fact_id!r} is a mixed / non-FX aggregate with no single currency"
            )
            continue

        denied = [
            term for term in fact["deny_terms"]
            if re.search(r"\b" + re.escape(term) + r"\b", text.lower())
        ]
        if denied:
            failures.append(
                f"Gate 7 (meaning): claim {text!r} references {fact_id!r} but uses "
                f"contradictory term(s) {denied} -- exact value, wrong meaning"
            )
            continue

        passing.append((claim, fact_id, fact))

    # Gate 8 + Gate 10: coverage. Every numeric token in the published prose must be
    # backed by a passing claim, OR equal a registered count fact (structural counts
    # like "all 5 obligations"), OR be a bare 4-digit year.
    # `covered_values` is the TIGHT set (fact value + scaled claimed value of each
    # passing claim) returned for explain()'s backstop reconciliation. `blessed` also
    # folds in numbers parsed from the claim text, used only for this Gate-8 check.
    covered_values: set = set()
    for claim, _fact_id, fact in passing:
        covered_values.add(fact["value"])
        covered_values.update(_claim_candidate_values(claim))
    blessed: set = set(covered_values)
    for claim, _fact_id, fact in passing:
        for _tok, val, _pct in _extract_numbers(claim["text"]):
            blessed.add(val)

    count_values = _count_fact_values(fact_table)
    uncovered: list = []
    for token, value, is_pct in _extract_numbers(prose_concat or ""):
        cands = [value] + ([value / 100.0] if is_pct else [])
        if any(math.isclose(c, b, rel_tol=_NUM_REL_TOL, abs_tol=_NUM_ABS_TOL) for c in cands for b in blessed):
            continue
        if any(math.isclose(value, cf, rel_tol=0.0, abs_tol=_NUM_ABS_TOL) for cf in count_values):
            continue
        if value == int(value) and 1900 <= value <= 2100:  # bare year
            continue
        uncovered.append((token.strip(), value))

    for token, _value in uncovered:
        failures.append(
            f"Gate 8 (coverage): prose states {token!r} with no passing claim to back it"
        )

    return ClaimVerificationResult(
        verified=not failures,
        failures=tuple(failures),
        uncovered=tuple(uncovered),
        covered_values=frozenset(covered_values),
    )


# --------------------------------------------------------------------------- #
# Quarantine: strip unverified quantitative statements from published prose
# --------------------------------------------------------------------------- #

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _statement_has_uncovered_number(statement: str, uncovered_values: tuple) -> bool:
    if not uncovered_values:
        return False
    for _tok, value, _pct in _extract_numbers(statement):
        if any(math.isclose(value, u, rel_tol=_NUM_REL_TOL, abs_tol=_NUM_ABS_TOL) for u in uncovered_values):
            return True
    return False


def _quarantine_paragraph(text: str, uncovered_values: tuple) -> tuple:
    """Drops whole sentences that contain an unverified number; keeps the rest."""

    if not text or not uncovered_values:
        return text, ()
    kept, dropped = [], []
    for sentence in _SENTENCE_SPLIT_RE.split(text.strip()):
        if not sentence:
            continue
        (dropped if _statement_has_uncovered_number(sentence, uncovered_values) else kept).append(sentence)
    return " ".join(kept), tuple(dropped)


def _quarantine_items(items, uncovered_values: tuple) -> tuple:
    kept, dropped = [], []
    for item in items:
        (dropped if _statement_has_uncovered_number(item, uncovered_values) else kept).append(item)
    return tuple(kept), tuple(dropped)


# --------------------------------------------------------------------------- #
# Response parsing -- structured JSON preferred, strict text-section fallback
# --------------------------------------------------------------------------- #


def _parse_json_response(raw: str) -> Optional[dict]:
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(parsed, dict):
        return None
    if "summary_text" not in parsed and "summary" not in parsed:
        return None

    cited_facts_raw = parsed.get("cited_facts") or []
    cited_facts = tuple(e for e in cited_facts_raw if isinstance(e, dict)) if isinstance(cited_facts_raw, list) else ()

    # "claims" absent entirely -> None (fail closed). Present-but-not-a-list -> None too
    # (malformed). Present list (incl. empty) -> tuple.
    claims_raw = parsed.get("claims", None)
    claims = tuple(claims_raw) if isinstance(claims_raw, list) else None

    return {
        "summary": str(parsed.get("summary_text", parsed.get("summary", ""))),
        "key_findings": tuple(str(x) for x in (parsed.get("key_findings") or [])),
        "risk_notes": tuple(str(x) for x in (parsed.get("risk_notes") or [])),
        "recommendation": str(parsed.get("recommendation", "")),
        "cited_facts": cited_facts,
        "claims": claims,
    }


_SECTION_HEADERS = ("SUMMARY", "KEY FINDINGS", "RISK", "RECOMMENDATION", "CITED FACTS", "GROUNDING")
_CITED_FACT_LINE_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*[:=]\s*(.+)$")


def _parse_text_response(raw: str) -> Optional[dict]:
    sections: dict = {}
    current = None
    for line in raw.splitlines():
        stripped = line.strip()
        upper = stripped.upper().rstrip(":")
        matched = next((h for h in _SECTION_HEADERS if upper == h or upper.startswith(h)), None)
        if matched:
            current = matched
            sections.setdefault(current, [])
            continue
        if current and stripped:
            sections[current].append(stripped)

    if "SUMMARY" not in sections:
        return None

    def bullets(key):
        return tuple(line.lstrip("-* ").strip() for line in sections.get(key, []) if line.strip())

    cited_facts = []
    for line in sections.get("CITED FACTS", []):
        m = _CITED_FACT_LINE_RE.match(line.lstrip("-* ").strip())
        if not m:
            continue
        fact_id, raw_value = m.group(1), m.group(2).strip()
        try:
            cited_facts.append({"fact_id": fact_id, "value": float(raw_value.replace(",", "").replace("$", ""))})
        except ValueError:
            continue

    return {
        "summary": " ".join(sections.get("SUMMARY", [])),
        "key_findings": bullets("KEY FINDINGS"),
        "risk_notes": bullets("RISK"),
        "recommendation": " ".join(sections.get("RECOMMENDATION", [])),
        "cited_facts": tuple(cited_facts),
        # The plain-text fallback format carries no structured claims -> fail closed for
        # quantitative output, exactly like a JSON response that omits "claims".
        "claims": None,
    }


def _parse_response(raw: str) -> Optional[dict]:
    return _parse_json_response(raw) or _parse_text_response(raw)


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def explain(
    scenario: MarketScenario,
    config: GAConfig,
    ga_result: GAResult,
    validation_report: ValidationReport,
    scenario_brief: ScenarioBrief,
    client: Optional[QwenClient] = None,
) -> RecommendationReport:
    """Calls Qwen (via `client`, or the project's default client if none is injected)
    exactly once, strictly after ValidationReport already exists. Never raises: any
    failure (missing configuration, timeout, malformed response) is caught and returned
    as RecommendationReport(available=False, failure_reason=...). GAResult and
    ValidationReport are never touched.

    Trust: `verified` is the authoritative signal. It is True only for a parseable
    response whose every quantitative claim passes `verify_claims`. When verification
    fails, `available` stays True, `verified` is False, the offending quantitative
    sentences are quarantined out of summary_text/key_findings/recommendation and moved
    into `verification_failures`, and number-free qualitative text remains visible."""

    # scenario/config are part of the stable interface but no longer read here: Qwen is
    # given only the compact narrator context below, so there is no 3rd decode/simulate
    # pass and no narrative prose forwarded to the LLM.
    fact_table = _build_fact_table(ga_result.best_fitness_result, validation_report)
    context = _build_explanation_context(scenario_brief, ga_result, validation_report, fact_table=fact_table)
    facts_used = _facts_used_labels(context)

    resolved_client = client if client is not None else get_default_client()

    try:
        raw_response = resolved_client(SYSTEM_PROMPT, _build_user_prompt(context))
    except Exception as exc:  # noqa: BLE001 -- any client failure degrades gracefully, never propagates
        return RecommendationReport(
            summary_text="",
            grounding_facts_used=facts_used,
            available=False,
            verified=False,
            failure_reason=f"{type(exc).__name__}: {exc}",
        )

    parsed = _parse_response(raw_response)
    if parsed is None:
        return RecommendationReport(
            summary_text="",
            grounding_facts_used=facts_used,
            available=False,
            verified=False,
            failure_reason="malformed Qwen response: could not parse as the expected JSON or text-section format",
        )

    summary = parsed["summary"]
    key_findings = parsed["key_findings"]
    risk_notes = parsed["risk_notes"]
    recommendation = parsed["recommendation"]
    prose_concat = " ".join([summary, *key_findings, *risk_notes, recommendation])

    # Secondary numeric backstop + legacy cited_facts check, kept for continuity.
    grounding_passed, unsupported = ground_text(prose_concat, context)
    fact_reference_mismatches = _verify_fact_references(
        parsed.get("cited_facts", ()), {**context["facts"], **context["breach_facts"]}
    )

    # Authoritative structured verification.
    claim_check = verify_claims(parsed["claims"], prose_concat, fact_table)
    uncovered_values = tuple(v for _tok, v in claim_check.uncovered)

    # Reconcile the secondary backstop with the authoritative check. verify_claims Gate 3
    # is sign-aware and stricter than ground_text; a prose number whose MAGNITUDE matches
    # a fact that a fully-verified claim vouches for (e.g. "net financing INCOME of $X"
    # for net_financing_cost = -X) is grounded. ground_text itself is unchanged: this
    # only drops tokens the stronger check already accepts; a number with no passing
    # claim is still flagged exactly as before.
    if unsupported and claim_check.covered_values:
        def _covered_by_a_verified_claim(token: str) -> bool:
            normalized = _normalize_token(token)
            if normalized is None:
                return False
            value = normalized[0]
            return any(math.isclose(abs(value), abs(c), rel_tol=0.01, abs_tol=0.5)
                       for c in claim_check.covered_values)

        unsupported = tuple(t for t in unsupported if not _covered_by_a_verified_claim(t))
        grounding_passed = not unsupported

    safe_summary, dropped_summary = _quarantine_paragraph(summary, uncovered_values)
    safe_findings, dropped_findings = _quarantine_items(key_findings, uncovered_values)
    safe_risks, dropped_risks = _quarantine_items(risk_notes, uncovered_values)
    safe_recommendation, dropped_recommendation = _quarantine_paragraph(recommendation, uncovered_values)

    quarantine_notes = tuple(
        f'quarantined unverified quantitative statement: "{s}"'
        for s in (*dropped_summary, *dropped_findings, *dropped_risks, *dropped_recommendation)
    )
    verification_failures = claim_check.failures + quarantine_notes

    return RecommendationReport(
        summary_text=safe_summary,
        key_findings=tuple(safe_findings) + tuple(f"[Risk] {r}" for r in safe_risks),
        recommendation=safe_recommendation,
        grounding_facts_used=facts_used,
        unsupported_claims=unsupported,
        fact_reference_mismatches=fact_reference_mismatches,
        grounding_passed=grounding_passed,
        verified=claim_check.verified,
        verification_failures=verification_failures,
        available=True,
        failure_reason="",
    )
