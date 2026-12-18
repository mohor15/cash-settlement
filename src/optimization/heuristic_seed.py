"""Deterministic treasury heuristic + chromosome adapter, for GA v2 warm start.

`build_heuristic_plan` is the E3 research heuristic (scratchpad/research_e3_heuristic.py)
MOVED VERBATIM -- not redesigned. It is a pure, RNG-free, forward-looking policy that
returns a `CashManagementPlan`. `plan_to_chromosome` is the inverse of
`chromosome.py::_decode_gene`: it encodes that plan as a `Chromosome` so it can be placed
in the GA v2 population and protected by elitism.

Additive module: nothing here is imported or executed unless
`run_ga(..., economic_mode=True, warm_start=True)` is requested.

HEURISTIC RULES (fixed before any result was inspected):
R1  Release every obligation at its earliest_time.
R2  Project each account's scheduled movements (opening balance, cash flows, obligations
    charged at earliest_time; cash flows before obligations within a tick). Track the
    running balance and its intraday minimum.
R3  BORROW to protect the minimum threshold: if the projected intraday minimum would fall
    below min_threshold, borrow (min_threshold - projected_min) in the account's currency
    at scenario.start_time, cheapest-rate borrowing facilities first, up to each
    facility's max_amount. If capacity is short, borrow the max available.
R4  REPAY when recovered: if (end-of-day balance - principal) stays >= min_threshold,
    repay the full principal at min(currency_cutoff - 30, end_time - 30); else don't.
R5  LEND genuine surplus: surplus = projected_min_after_borrow_and_repay - min_threshold;
    if surplus > 1,000,000, lend min(surplus, capacity) into the HIGHEST-rate same-currency
    lending facility, at max(latest obligation earliest_time, latest cash-flow time,
    repay_time) + 15, clamped to currency_cutoff - 5.
R6  FX only if forced (no same-currency borrowing capacity). R7 No transfers.
"""

from __future__ import annotations

import copy

from src.data.enums import ActionType
from src.data.scenario import (
    get_account,
    get_borrowing_facility,
    get_cutoff,
    get_lending_facility,
)
from src.data.schemas import (
    ActionGene,
    CashAction,
    CashManagementPlan,
    Chromosome,
    ObligationDecision,
)
from src.optimization.chromosome import _reference_amount, max_time_slot

LEND_MIN_SURPLUS = 1_000_000.0


# --------------------------------------------------------------------------- #
# E3 heuristic -- moved verbatim
# --------------------------------------------------------------------------- #


def _project_min(account, cash_flows, obligations, extra):
    """R2: running-balance projection of scheduled movements. `extra` = list of
    (time, delta, kind) discretionary movements to fold in. Returns (min_bal, end_bal)."""
    ev = []
    for cf in cash_flows:
        ev.append((cf.time, 0, cf.amount))            # tie-break 0 = cash flow first
    for ob in obligations:
        ev.append((ob.earliest_time, 1, -ob.amount))  # tie-break 1 = obligation after
    for (t, delta, _kind) in extra:
        ev.append((t, 2, delta))                      # tie-break 2 = discretionary last
    ev.sort()
    bal = account.opening_balance
    mn = bal
    for _t, _o, delta in ev:
        bal += delta
        mn = min(mn, bal)
    return mn, bal


def build_heuristic_plan(scenario):
    start = scenario.start_time
    actions = []
    trace = []
    cutoff = {c.code: get_cutoff(scenario, c.code) for c in scenario.currencies}

    cf_by_acc = {}
    ob_by_acc = {}
    for cf in scenario.cash_flows:
        cf_by_acc.setdefault(cf.account_id, []).append(cf)
    for ob in scenario.obligations:
        ob_by_acc.setdefault(ob.account_id, []).append(ob)

    borrow_by_acc = {}   # account_id -> principal borrowed
    repay_time_by_acc = {}

    for acc in scenario.accounts:
        cfs = cf_by_acc.get(acc.account_id, [])
        obs = ob_by_acc.get(acc.account_id, [])
        mn, end = _project_min(acc, cfs, obs, [])

        # R3 -- borrow to protect threshold
        if mn < acc.min_threshold - 1e-6:
            need = acc.min_threshold - mn
            facs = sorted((f for f in scenario.borrowing_facilities
                           if f.currency == acc.currency and f.available),
                          key=lambda f: f.rate_bps)
            got = 0.0
            for f in facs:
                if got >= need - 1e-6:
                    break
                take = min(f.max_amount, need - got)
                if take <= 0:
                    continue
                actions.append(CashAction(ActionType.BORROW, start, acc.currency, round(take, 2),
                                          dest_account_id=acc.account_id, facility_id=f.facility_id))
                trace.append(f"R3 BORROW {take:,.0f} {acc.currency.value} <- {f.facility_id}"
                             f" @ {start} for {acc.account_id} (need {need:,.0f}, proj_min {mn:,.0f})")
                got += take
            borrow_by_acc[acc.account_id] = got
            if got < need - 1e-6:
                trace.append(f"R6 note: {acc.account_id} still short by {need - got:,.0f} "
                             f"{acc.currency.value} after exhausting borrowing capacity "
                             f"(FX fallback not implemented for this demo family; no same-"
                             f"currency capacity gap expected in demo-202x)")

    # R4 -- repay when recovered
    for acc in scenario.accounts:
        B = borrow_by_acc.get(acc.account_id, 0.0)
        if B <= 0:
            continue
        cfs = cf_by_acc.get(acc.account_id, [])
        obs = ob_by_acc.get(acc.account_id, [])
        _mn_wb, end_wb = _project_min(acc, cfs, obs, [(scenario.start_time, B, "borrow")])
        if end_wb - B >= acc.min_threshold - 1e-6:
            rt = min(cutoff[acc.currency] - 30, scenario.end_time - 30)
            repay_time_by_acc[acc.account_id] = rt
            facs = sorted((f for f in scenario.borrowing_facilities
                           if f.currency == acc.currency), key=lambda f: f.rate_bps)
            remaining = B
            for f in facs:
                if remaining <= 1e-6:
                    break
                amt = min(f.max_amount, remaining)
                actions.append(CashAction(ActionType.REPAY, rt, acc.currency, round(amt, 2),
                                          source_account_id=acc.account_id, facility_id=f.facility_id))
                trace.append(f"R4 REPAY {amt:,.0f} {acc.currency.value} -> {f.facility_id} @ {rt} "
                             f"from {acc.account_id} (end_wb {end_wb:,.0f})")
                remaining -= amt
        else:
            trace.append(f"R4 note: {acc.account_id} NOT repaying (end_wb {end_wb:,.0f} - B {B:,.0f} "
                         f"< threshold {acc.min_threshold:,.0f}); flat fee already paid")

    # R5 -- lend genuine surplus
    for acc in scenario.accounts:
        cfs = cf_by_acc.get(acc.account_id, [])
        obs = ob_by_acc.get(acc.account_id, [])
        B = borrow_by_acc.get(acc.account_id, 0.0)
        rt = repay_time_by_acc.get(acc.account_id)
        extra = []
        if B > 0:
            extra.append((scenario.start_time, B, "borrow"))
        if rt is not None:
            extra.append((rt, -B, "repay"))
        mn_after, _end_after = _project_min(acc, cfs, obs, extra)
        surplus = mn_after - acc.min_threshold
        if surplus <= LEND_MIN_SURPLUS:
            continue
        lfacs = sorted((f for f in scenario.lending_facilities
                        if f.currency == acc.currency and f.available),
                       key=lambda f: f.rate_bps, reverse=True)
        if not lfacs:
            continue
        f = lfacs[0]
        amt = min(surplus, f.max_amount)
        base_t = max([o.earliest_time for o in obs] + [c.time for c in cfs] + [rt or scenario.start_time])
        lt = min(base_t + 15, cutoff[acc.currency] - 5)
        actions.append(CashAction(ActionType.LEND, lt, acc.currency, round(amt, 2),
                                  source_account_id=acc.account_id, facility_id=f.facility_id))
        trace.append(f"R5 LEND {amt:,.0f} {acc.currency.value} -> {f.facility_id} @ {lt} "
                     f"from {acc.account_id} (surplus {surplus:,.0f})")

    releases = [ObligationDecision(o.obligation_id, o.earliest_time) for o in scenario.obligations]
    return CashManagementPlan(obligation_decisions=releases, actions=actions), trace


# --------------------------------------------------------------------------- #
# plan -> chromosome  (inverse of chromosome.py::_decode_gene)
# --------------------------------------------------------------------------- #


def plan_to_chromosome(plan: CashManagementPlan, scenario, config, chromosome_id: str = "heuristic"):
    """Encode a CashManagementPlan as a Chromosome. Deterministic; consumes no RNG.

    Returns (chromosome, dropped) where `dropped` is the list of (action_type, amount)
    tuples that did NOT fit in `config.max_discretionary_actions` slots (the 12 largest
    |amount| actions are kept). Obligation release times are stored minute-exact
    (ObligationDecision is not grid-quantised); action times are snapped to the
    config.time_grid_step grid via round() -- see preflight_encoding() for the exact
    economic delta this causes.
    """
    slot_cap = max_time_slot(scenario, config)
    step = config.time_grid_step
    start = scenario.start_time
    n_slots = config.max_discretionary_actions

    def to_slot(t: int) -> int:
        return max(0, min(slot_cap, round((t - start) / step)))

    ordered = sorted(plan.actions, key=lambda a: -abs(a.amount))
    kept, dropped = ordered[:n_slots], ordered[n_slots:]

    genes: list[ActionGene] = []
    for a in kept:
        if a.action_type == ActionType.BORROW:
            our, cpty = a.dest_account_id, a.facility_id
            frac = a.amount / get_borrowing_facility(scenario, a.facility_id).max_amount
        elif a.action_type == ActionType.REPAY:
            our, cpty = a.source_account_id, a.facility_id
            frac = a.amount / get_borrowing_facility(scenario, a.facility_id).max_amount
        elif a.action_type == ActionType.LEND:
            our, cpty = a.source_account_id, a.facility_id
            frac = a.amount / get_lending_facility(scenario, a.facility_id).max_amount
        elif a.action_type == ActionType.WITHDRAW_LENDING:
            our, cpty = a.dest_account_id, a.facility_id
            frac = a.amount / get_lending_facility(scenario, a.facility_id).max_amount
        elif a.action_type in (ActionType.TRANSFER, ActionType.FX_CONVERT):
            our, cpty = a.source_account_id, a.dest_account_id
            frac = a.amount / _reference_amount(scenario, get_account(scenario, a.source_account_id).currency)
        else:
            continue  # SETTLE / HOLD -- not a discretionary action gene
        genes.append(ActionGene(
            enabled=True, action_type=a.action_type, time_slot=to_slot(a.time),
            our_account_id=our, counterparty_id=cpty,
            amount_fraction=max(0.0, min(1.0, frac)),
        ))

    hold_acc = scenario.accounts[0].account_id
    while len(genes) < n_slots:
        genes.append(ActionGene(enabled=False, action_type=ActionType.HOLD, time_slot=0,
                                our_account_id=hold_acc, counterparty_id=hold_acc, amount_fraction=0.0))

    ob_genes = [ObligationDecision(d.obligation_id, d.execute_time) for d in plan.obligation_decisions]
    chromo = Chromosome(chromosome_id=chromosome_id, obligation_genes=ob_genes, action_genes=genes)
    return chromo, [(a.action_type.value, a.amount) for a in dropped]


# --------------------------------------------------------------------------- #
# K0 preflight
# --------------------------------------------------------------------------- #


def _genes_equal(a: Chromosome, b: Chromosome) -> bool:
    if [(d.obligation_id, d.execute_time) for d in a.obligation_genes] != \
       [(d.obligation_id, d.execute_time) for d in b.obligation_genes]:
        return False
    for g1, g2 in zip(a.action_genes, b.action_genes):
        if (g1.enabled, g1.action_type, g1.time_slot, g1.our_account_id, g1.counterparty_id,
                g1.amount_fraction) != (g2.enabled, g2.action_type, g2.time_slot, g2.our_account_id,
                                        g2.counterparty_id, g2.amount_fraction):
            return False
    return len(a.action_genes) == len(b.action_genes)


def preflight_encoding(scenario, config) -> dict:
    """K0: encode -> repair -> decode -> simulate. Reports exact vs encoded heuristic P&L,
    repair idempotence, feasibility of both, and any actions dropped over the 12-slot cap.
    Never assumes equivalence -- callers must inspect the returned dict."""
    from src.optimization.chromosome import decode
    from src.optimization.economic_ranking import is_feasible, pnl
    from src.optimization.repair import repair
    from src.simulation.metrics import compute_metrics
    from src.simulation.simulator import run_simulation

    n_ob = len(scenario.obligations)
    plan, trace = build_heuristic_plan(scenario)
    exact_m = compute_metrics(scenario, run_simulation(scenario, plan))

    chrom, dropped = plan_to_chromosome(plan, scenario, config, "heuristic")
    chrom_pre = copy.deepcopy(chrom)
    repair(chrom, scenario, config)
    repair_idempotent = _genes_equal(chrom_pre, chrom)

    decoded_plan = decode(chrom, scenario, config)
    enc_m = compute_metrics(scenario, run_simulation(scenario, decoded_plan))

    exact_pnl = pnl(exact_m)
    enc_pnl = pnl(enc_m)
    return {
        "exact_heuristic_pnl": exact_pnl,
        "encoded_heuristic_pnl": enc_pnl,
        "exact_vs_encoded_delta": enc_pnl - exact_pnl,
        "exact_obligations": exact_m.settlement_obligations_met,
        "encoded_obligations": enc_m.settlement_obligations_met,
        "exact_hard_violations": exact_m.hard_constraint_violations,
        "encoded_hard_violations": enc_m.hard_constraint_violations,
        "exact_feasible": is_feasible(exact_m, n_ob),
        "encoded_feasible": is_feasible(enc_m, n_ob),
        "repair_idempotent": repair_idempotent,
        "plan_action_count": len(plan.actions),
        "decoded_action_count": len(decoded_plan.actions),
        "n_actions_dropped_over_cap": len(dropped),
        "dropped": dropped,
        "trace": trace,
        "protected_baseline_pnl": enc_pnl,  # per PHASE 2: the ENCODED/REPAIRED chromosome's P&L
        "protected_baseline_pnl_note": (
            "protected baseline = encoded/repaired chromosome P&L "
            "(exact heuristic P&L kept only for reference)"
        ),
    }
