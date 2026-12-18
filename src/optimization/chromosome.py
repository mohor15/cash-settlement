"""Chromosome representation and decoding.

REPRESENTATION (fixed-length, documented per section 13 of the design brief):

  Chromosome
    obligation_genes: one ObligationDecision per SettlementObligation in the scenario
                       (same fixed count and order as scenario.obligations). Each gene
                       just carries `execute_time`; a non-flexible obligation's gene is
                       always pinned back to `earliest_time` by repair().
    action_genes:      a FIXED-LENGTH list of `config.max_discretionary_actions`
                       ActionGene slots. A slot can be disabled (contributes nothing) or
                       encode one BORROW/REPAY/LEND/WITHDRAW_LENDING/TRANSFER/FX_CONVERT
                       action. Fixed length (rather than a variable-length action list)
                       keeps crossover/mutation simple: any position in any chromosome
                       can be swapped/perturbed independently without ever changing the
                       chromosome's shape.

Decoding (`decode`) turns a Chromosome + frozen scenario into a `CashManagementPlan` the
simulator can run. Decoding never raises on a structurally-bad gene -- it just skips it
(treated as HOLD) -- because repair() is expected to have already neutralized any
structurally invalid genes; decode re-checks defensively so it is safe to call on a
freshly-crossed-over or freshly-mutated (not yet repaired) chromosome too.

Amount sizing: BORROW/REPAY/LEND/WITHDRAW_LENDING scale `amount_fraction` against the
referenced facility's `max_amount` (a natural, currency-correct scale). TRANSFER/
FX_CONVERT have no facility to anchor to, so they scale against `_reference_amount`,
the largest single obligation or cash-flow amount in that currency in the scenario --
a reasonable "typical flow size" ceiling. Economic/cash feasibility beyond structural
validity (e.g. insufficient balance, facility capacity already used up) is NOT checked
here -- the simulator's managers already reject infeasible actions safely (a no-op, not
a crash) and log an ACTION_REJECTED event when they do, so an over-sized or
already-exhausted-capacity gene simply fails to execute rather than corrupting state.

One class of infeasibility IS checked here rather than left to the simulator: whether an
FX_CONVERT gene's currency pair has an exchange rate defined at all. Unlike a balance or
facility-capacity shortfall (which depends on the runtime history of a specific
simulation and can only be known once the simulator runs), rate existence is a static
fact about the frozen scenario -- an FX_CONVERT between two currencies with no rate can
NEVER succeed, in any chromosome, in any generation. Filtering it out here (in
`validate_gene` and `random_gene`) removes a class of always-useless genes from the
search space entirely, rather than merely detecting them after the fact.
"""

from __future__ import annotations

import random
from typing import Optional

from src.data.enums import ActionType
from src.data.schemas import (
    ActionGene,
    CashAction,
    CashManagementPlan,
    Chromosome,
    GAConfig,
    MarketScenario,
    ObligationDecision,
)
from src.data.scenario import (
    accounts_for_currency,
    effective_release_deadline,
    find_fx_rate,
    get_account,
    get_borrowing_facility,
    get_lending_facility,
)

_DISCRETIONARY_TYPES = [
    ActionType.BORROW,
    ActionType.REPAY,
    ActionType.LEND,
    ActionType.WITHDRAW_LENDING,
    ActionType.TRANSFER,
    ActionType.FX_CONVERT,
]


def max_time_slot(scenario: MarketScenario, config: GAConfig) -> int:
    return max(0, (scenario.end_time - scenario.start_time) // config.time_grid_step)


def time_from_slot(scenario: MarketScenario, config: GAConfig, slot: int) -> int:
    span_slots = max_time_slot(scenario, config)
    slot = max(0, min(slot, span_slots))
    return scenario.start_time + slot * config.time_grid_step


def _reference_amount(scenario: MarketScenario, currency) -> float:
    candidates = [o.amount for o in scenario.obligations if o.currency == currency]
    candidates += [abs(cf.amount) for cf in scenario.cash_flows if cf.currency == currency]
    return max(candidates) if candidates else 10_000_000.0


def validate_gene(gene: ActionGene, scenario: MarketScenario) -> bool:
    """Structural validity only (ids exist, currencies line up) -- no balance/capacity check."""

    try:
        account = get_account(scenario, gene.our_account_id)
    except KeyError:
        return False

    if gene.action_type in (ActionType.BORROW, ActionType.REPAY):
        try:
            facility = get_borrowing_facility(scenario, gene.counterparty_id)
        except KeyError:
            return False
        return facility.currency == account.currency
    if gene.action_type in (ActionType.LEND, ActionType.WITHDRAW_LENDING):
        try:
            facility = get_lending_facility(scenario, gene.counterparty_id)
        except KeyError:
            return False
        return facility.currency == account.currency
    if gene.action_type == ActionType.TRANSFER:
        try:
            dest = get_account(scenario, gene.counterparty_id)
        except KeyError:
            return False
        return dest.currency == account.currency and dest.account_id != account.account_id
    if gene.action_type == ActionType.FX_CONVERT:
        try:
            dest = get_account(scenario, gene.counterparty_id)
        except KeyError:
            return False
        if dest.currency == account.currency:
            return False
        # A currency pair with no defined rate can never execute -- see module docstring.
        return find_fx_rate(scenario, account.currency, dest.currency) is not None
    return gene.action_type in (ActionType.HOLD, ActionType.SETTLE)


def _decode_gene(gene: ActionGene, scenario: MarketScenario, config: GAConfig) -> Optional[CashAction]:
    if not gene.enabled or not validate_gene(gene, scenario):
        return None

    account = get_account(scenario, gene.our_account_id)
    currency = account.currency
    time = time_from_slot(scenario, config, gene.time_slot)
    frac = max(0.0, min(1.0, gene.amount_fraction))

    if gene.action_type == ActionType.BORROW:
        facility = get_borrowing_facility(scenario, gene.counterparty_id)
        return CashAction(ActionType.BORROW, time, currency, frac * facility.max_amount,
                           facility_id=facility.facility_id, dest_account_id=account.account_id)
    if gene.action_type == ActionType.REPAY:
        facility = get_borrowing_facility(scenario, gene.counterparty_id)
        return CashAction(ActionType.REPAY, time, currency, frac * facility.max_amount,
                           facility_id=facility.facility_id, source_account_id=account.account_id)
    if gene.action_type == ActionType.LEND:
        facility = get_lending_facility(scenario, gene.counterparty_id)
        return CashAction(ActionType.LEND, time, currency, frac * facility.max_amount,
                           facility_id=facility.facility_id, source_account_id=account.account_id)
    if gene.action_type == ActionType.WITHDRAW_LENDING:
        facility = get_lending_facility(scenario, gene.counterparty_id)
        return CashAction(ActionType.WITHDRAW_LENDING, time, currency, frac * facility.max_amount,
                           facility_id=facility.facility_id, dest_account_id=account.account_id)
    if gene.action_type == ActionType.TRANSFER:
        dest = get_account(scenario, gene.counterparty_id)
        ref = _reference_amount(scenario, currency)
        return CashAction(ActionType.TRANSFER, time, currency, frac * ref,
                           source_account_id=account.account_id, dest_account_id=dest.account_id)
    if gene.action_type == ActionType.FX_CONVERT:
        dest = get_account(scenario, gene.counterparty_id)
        ref = _reference_amount(scenario, currency)
        return CashAction(ActionType.FX_CONVERT, time, currency, frac * ref,
                           source_account_id=account.account_id, dest_account_id=dest.account_id)
    return None


def decode(chromosome: Chromosome, scenario: MarketScenario, config: GAConfig) -> CashManagementPlan:
    actions = []
    for gene in chromosome.action_genes:
        action = _decode_gene(gene, scenario, config)
        if action is not None:
            actions.append(action)
    obligation_decisions = [
        ObligationDecision(d.obligation_id, d.execute_time) for d in chromosome.obligation_genes
    ]
    return CashManagementPlan(obligation_decisions=obligation_decisions, actions=actions)


def random_gene(scenario: MarketScenario, config: GAConfig, rng: random.Random) -> ActionGene:
    for _ in range(8):  # a few structural retries before giving up and returning a disabled HOLD
        action_type = rng.choice(_DISCRETIONARY_TYPES)
        account = rng.choice(scenario.accounts)

        counterparty_id = None
        if action_type in (ActionType.BORROW, ActionType.REPAY):
            candidates = [f for f in scenario.borrowing_facilities if f.currency == account.currency]
            if candidates:
                counterparty_id = rng.choice(candidates).facility_id
        elif action_type in (ActionType.LEND, ActionType.WITHDRAW_LENDING):
            candidates = [f for f in scenario.lending_facilities if f.currency == account.currency]
            if candidates:
                counterparty_id = rng.choice(candidates).facility_id
        elif action_type == ActionType.TRANSFER:
            candidates = [
                a for a in accounts_for_currency(scenario, account.currency) if a.account_id != account.account_id
            ]
            if candidates:
                counterparty_id = rng.choice(candidates).account_id
        elif action_type == ActionType.FX_CONVERT:
            candidates = [
                a for a in scenario.accounts
                if a.currency != account.currency
                and find_fx_rate(scenario, account.currency, a.currency) is not None
            ]
            if candidates:
                counterparty_id = rng.choice(candidates).account_id

        if counterparty_id is None:
            continue

        return ActionGene(
            enabled=rng.random() < 0.5,
            action_type=action_type,
            time_slot=rng.randint(0, max_time_slot(scenario, config)),
            our_account_id=account.account_id,
            counterparty_id=counterparty_id,
            amount_fraction=rng.uniform(0.1, 1.0),
        )

    return ActionGene(
        enabled=False, action_type=ActionType.HOLD, time_slot=0,
        our_account_id=scenario.accounts[0].account_id,
        counterparty_id=scenario.accounts[0].account_id, amount_fraction=0.0,
    )


def _projected_balance_before(
    scenario: MarketScenario,
    account,
    at_time: int,
    lend_time: int,
    lend_amount: float,
    exclude_obligation_id: Optional[str] = None,
    exclude_flow_id: Optional[str] = None,
) -> float:
    """Conservative, SCENARIO-LEVEL-ONLY projection of `account`'s balance strictly
    before `at_time` -- used only to size a candidate WITHDRAW_LENDING gene, never to
    simulate. Deliberately narrow: opening_balance, plus every OTHER known cash flow and
    obligation on this account that is certain to have happened by `at_time` (excluding
    the one candidate liquidity event this projection is being computed for, via
    `exclude_obligation_id`/`exclude_flow_id`, so it is never counted twice), plus the
    known effect of `lend_gene` itself (the one discretionary action this function is
    already aware of, since it's an argument to paired_withdraw_gene).

    It does NOT model any of the chromosome's OTHER discretionary actions (other
    BORROW/LEND/TRANSFER/FX_CONVERT/WITHDRAW_LENDING genes) -- that would mean inspecting
    and interpreting the rest of the chromosome's effects, which is indistinguishable
    from re-implementing the simulator here. This is intentionally out of scope (see
    paired_withdraw_gene's docstring).

    Conservative direction: every OTHER obligation on this account is assumed to settle
    at its earliest possible moment (earliest_time) -- the cash-tightest assumption
    available without knowing what the chromosome's own obligation_genes will actually
    decide. This can never UNDERSTATE a genuine liquidity risk; it can only overstate one
    (by assuming an obligation drains the account earlier, or a bit more of it, than the
    GA might ultimately choose), which is the safe direction to be wrong in here.
    """

    balance = account.opening_balance
    if lend_time < at_time:
        balance -= lend_amount
    for cf in scenario.cash_flows:
        if cf.account_id == account.account_id and cf.flow_id != exclude_flow_id and cf.time < at_time:
            balance += cf.amount
    for ob in scenario.obligations:
        if (
            ob.account_id == account.account_id
            and ob.obligation_id != exclude_obligation_id
            and ob.earliest_time < at_time
        ):
            balance -= ob.amount
    return balance


def _find_future_liquidity_gap(
    scenario: MarketScenario, account, lend_time: int, lend_amount: float
) -> tuple[Optional[int], float]:
    """Scans this account's future obligations and outflow cash-flows strictly after
    `lend_time`, in chronological order, and returns `(need_time, gap)` for the FIRST
    one with a genuine projected shortfall, or `(None, 0.0)` if none has one.

    For each candidate: `required = account.min_threshold + need_amount` (the account
    must cover the draw AND remain at/above its own threshold afterward);
    `gap = max(0, required - projected_balance_just_before_the_candidate)`. A candidate
    already fully covered by projected balance (gap == 0) is skipped -- its mere
    existence is not evidence of a liquidity need, only an actual projected shortfall is.
    """

    candidates: list[tuple[int, float, Optional[str], Optional[str]]] = []
    for ob in scenario.obligations:
        if ob.account_id == account.account_id and ob.earliest_time > lend_time:
            candidates.append((ob.earliest_time, ob.amount, ob.obligation_id, None))
    for cf in scenario.cash_flows:
        if cf.account_id == account.account_id and cf.amount < 0 and cf.time > lend_time:
            candidates.append((cf.time, -cf.amount, None, cf.flow_id))
    candidates.sort(key=lambda c: c[0])

    for need_time, need_amount, obligation_id, flow_id in candidates:
        projected = _projected_balance_before(
            scenario, account, need_time, lend_time, lend_amount,
            exclude_obligation_id=obligation_id, exclude_flow_id=flow_id,
        )
        required = account.min_threshold + need_amount
        gap = max(0.0, required - projected)
        if gap > 0.0:
            return need_time, gap

    return None, 0.0


def paired_withdraw_gene(
    lend_gene: ActionGene, scenario: MarketScenario, config: GAConfig, rng: random.Random
) -> Optional[ActionGene]:
    """Builds a WITHDRAW_LENDING gene paired with an existing enabled LEND gene, SIZED
    AND TIMED to a genuine projected liquidity gap rather than an arbitrary fraction/time.

    Structural guarantees (unchanged from the original version): same account/facility as
    `lend_gene` (so it is always structurally valid -- LEND already passed the same
    currency-match check), a time_slot strictly AFTER the LEND's (never equal -- see
    src/simulation/simulator.py's _ACTION_ORDER, where WITHDRAW_LENDING is processed
    before LEND at the same tick), and an amount that never exceeds what was lent.

    Economic guarantee (new): the withdrawal is only created when
    `_find_future_liquidity_gap` identifies a genuine projected shortfall on this
    account -- computed from frozen scenario-level facts only (opening balance, known
    cash flows, other obligations assumed to settle at their earliest time, and this
    LEND's own known draw), never by simulating. The withdrawal amount is
    `min(gap, lend_amount)` (never more than the gap calls for, never more than was
    lent), and its time targets the identified need's own time (at/immediately before
    it -- see _find_future_liquidity_gap), not an arbitrary later point.

    Returns None -- a safe no-op for the caller -- when there is no time slot left after
    the LEND, the LEND gene requests nothing (amount_fraction <= 0) to withdraw, or no
    future obligation/outflow on this account shows a genuine projected gap."""

    slot_cap = max_time_slot(scenario, config)
    if lend_gene.time_slot >= slot_cap or lend_gene.amount_fraction <= 0.0:
        return None

    lend_time = time_from_slot(scenario, config, lend_gene.time_slot)
    account = get_account(scenario, lend_gene.our_account_id)
    facility = get_lending_facility(scenario, lend_gene.counterparty_id)
    lend_amount = lend_gene.amount_fraction * facility.max_amount

    need_time, gap = _find_future_liquidity_gap(scenario, account, lend_time, lend_amount)
    if need_time is None:
        return None

    target_slot = max(
        lend_gene.time_slot + 1,
        min(slot_cap, (need_time - scenario.start_time) // config.time_grid_step),
    )
    withdraw_amount = min(gap, lend_amount)
    amount_fraction = withdraw_amount / facility.max_amount

    return ActionGene(
        enabled=True,
        action_type=ActionType.WITHDRAW_LENDING,
        time_slot=target_slot,
        our_account_id=lend_gene.our_account_id,
        counterparty_id=lend_gene.counterparty_id,
        amount_fraction=amount_fraction,
    )


def random_obligation_gene(scenario: MarketScenario, rng: random.Random, obligation) -> ObligationDecision:
    if not obligation.flexible:
        return ObligationDecision(obligation.obligation_id, obligation.earliest_time)
    lo = obligation.earliest_time
    # Same bound repair() clamps to: min(deadline, hard_cutoff), tightened to rail_cutoff
    # only when realism.enable_payment_rail_cutoffs is on.
    hi = max(lo, effective_release_deadline(scenario, obligation))
    return ObligationDecision(obligation.obligation_id, rng.randint(lo, hi) if hi > lo else lo)


def random_chromosome(scenario: MarketScenario, config: GAConfig, rng: random.Random, chromosome_id: str) -> Chromosome:
    obligation_genes = [random_obligation_gene(scenario, rng, ob) for ob in scenario.obligations]
    action_genes = [random_gene(scenario, config, rng) for _ in range(config.max_discretionary_actions)]
    return Chromosome(chromosome_id=chromosome_id, obligation_genes=obligation_genes, action_genes=action_genes)


# --------------------------------------------------------------------------- #
# Cumulative multi-action liquidity repair (called from repair.py)
# --------------------------------------------------------------------------- #

_DRAIN_TYPES = (ActionType.LEND, ActionType.FX_CONVERT, ActionType.TRANSFER, ActionType.REPAY)
_OFFSET_TYPES = (ActionType.WITHDRAW_LENDING, ActionType.BORROW)


def apply_cumulative_liquidity_repair(chromosome: Chromosome, scenario: MarketScenario, config: GAConfig) -> None:
    """Chromosome-level repair pass: closes any projected threshold breach caused by the
    COMBINED effect of two or more enabled discretionary draining actions (LEND,
    FX_CONVERT, TRANSFER, REPAY -- every balance-REDUCING action type in the current
    ActionType model; BORROW and WITHDRAW_LENDING increase a balance, and SETTLE/HOLD are
    never decoded, see decode()) on the SAME account, by proportionally trimming just
    enough amount_fraction off the contributing genes to keep that account's projected
    balance at or above its threshold ahead of every future obligation/outflow on it.
    Mutates `chromosome.action_genes[*].amount_fraction` in place; never touches
    `enabled` or `time_slot`.

    This GENERALIZES rather than duplicates the existing single-action conservative
    projection already used by paired_withdraw_gene() (_projected_balance_before /
    _find_future_liquidity_gap): identical conservative philosophy (can only overstate a
    liquidity risk, never understate one), identical threshold formula (required =
    min_threshold + need_amount; a breach is projected iff running balance < required,
    matching bank_manager.check_threshold's own `balance >= min_threshold` boundary
    exactly), identical scope (only this account's own obligations and negative cash
    flows count as future "needs" -- no incoming TRANSFER crediting from another
    account's gene, no facility-capacity checks, no currency conversion beyond debiting
    the source account, no action-rejection modeling). The only generalization is
    summing EVERY draining/offsetting gene on the account chronologically instead of one
    lend_gene's own draw in isolation, and using each obligation's ALREADY-RESOLVED
    `execute_time` from `chromosome.obligation_genes` (clamped into range by the loop at
    the top of THIS SAME repair() call, so it is a known fact about this specific
    chromosome by the time this function runs) instead of the earliest_time fallback
    _find_future_liquidity_gap must use when called from mutation, where no such
    finalized chromosome context exists yet.

    Tick-ordering fidelity (see _ACTION_ORDER in src/simulation/simulator.py, which runs:
    cash flows, then actions sorted by _ACTION_ORDER, then settlement attempts, all
    within one tick): an action at the SAME time_slot as an obligation's resolved
    execute_time has already happened by the time settlement is attempted, so it is
    included inclusively (`<=`). An action at the same time as a negative-cash-flow
    "need" has NOT happened yet (cash flows apply before actions within a tick), so it is
    excluded (`<`).

    Fallback (existing repair() convention): if trimming every contributing gene to zero
    still cannot close a projected gap, that residual gap is not caused by discretionary
    actions at all (e.g. the obligation/cash-flow itself exceeds the account's own
    opening balance and inflows) and is left untouched -- the chromosome stays
    structurally valid (no gene is ever disabled or left in an invalid state by this
    function) and the simulator/fitness price in whatever breach remains, exactly as they
    already do today for any threshold breach.
    """

    decoded: dict[int, CashAction] = {}
    for i, gene in enumerate(chromosome.action_genes):
        action = _decode_gene(gene, scenario, config)
        if action is not None:
            decoded[i] = action

    execute_time_by_obligation = {d.obligation_id: d.execute_time for d in chromosome.obligation_genes}

    for account in scenario.accounts:
        drains = [
            {"index": i, "time": a.time, "amount": a.amount, "original_amount": a.amount}
            for i, a in decoded.items()
            if a.action_type in _DRAIN_TYPES and a.source_account_id == account.account_id and a.amount > 0.0
        ]
        if not drains:
            continue

        offsets = [
            (a.time, a.amount)
            for a in decoded.values()
            if a.action_type in _OFFSET_TYPES and a.dest_account_id == account.account_id and a.amount > 0.0
        ]

        account_obligations = [ob for ob in scenario.obligations if ob.account_id == account.account_id]
        account_cash_flows = [cf for cf in scenario.cash_flows if cf.account_id == account.account_id]
        account_outflows = [cf for cf in account_cash_flows if cf.amount < 0.0]

        # (need_time, need_amount, inclusive, exclude_key) -- exclude_key identifies the
        # need itself so `_balance_before` never subtracts a need from its own check.
        needs = [
            (execute_time_by_obligation[ob.obligation_id], ob.amount, True, ("ob", ob.obligation_id))
            for ob in account_obligations
        ]
        needs += [(cf.time, -cf.amount, False, ("cf", cf.flow_id)) for cf in account_outflows]
        needs.append((scenario.end_time, 0.0, True, ("eod", account.account_id)))
        if not needs:
            continue
        needs.sort(key=lambda n: n[0])

        def before(cutoff: int, inclusive: bool, exclude_key) -> float:
            """Conservative projected balance strictly-or-inclusively before `cutoff`,
            summing every OTHER known flow on this account (scenario cash flows +
            obligations at their resolved execute_time, exactly like
            _projected_balance_before does for a single obligation) plus every
            drain/offset gene on this chromosome -- generalized from one lend_gene's own
            draw to all of them. `inclusive` selects the tick-boundary rule for the
            candidate need being evaluated (see this function's own docstring); it is
            applied uniformly to every contributing flow, matching the real simulator's
            per-tick order (cash flows, then actions, then settlement attempts)."""

            balance = account.opening_balance
            for cf in account_cash_flows:
                if ("cf", cf.flow_id) == exclude_key:
                    continue
                if cf.time < cutoff or (inclusive and cf.time == cutoff):
                    balance += cf.amount
            for ob in account_obligations:
                if ("ob", ob.obligation_id) == exclude_key:
                    continue
                t = execute_time_by_obligation[ob.obligation_id]
                if t < cutoff or (inclusive and t == cutoff):
                    balance -= ob.amount
            for t, amount in offsets:
                if t < cutoff or (inclusive and t == cutoff):
                    balance += amount
            for d in drains:
                if d["amount"] <= 0.0:
                    continue
                if d["time"] < cutoff or (inclusive and d["time"] == cutoff):
                    balance -= d["amount"]
            return balance

        for need_time, need_amount, inclusive, exclude_key in needs:
            balance = before(need_time, inclusive, exclude_key)
            required = account.min_threshold + need_amount
            if balance >= required:
                continue

            gap = required - balance
            eligible = [
                d for d in drains
                if d["amount"] > 0.0 and (d["time"] < need_time or (inclusive and d["time"] == need_time))
            ]
            total_eligible = sum(d["amount"] for d in eligible)
            if total_eligible <= 0.0:
                continue  # residual gap is not caused by any discretionary drain on this account

            trim_needed = min(gap, total_eligible)
            for d in eligible:
                d["amount"] -= trim_needed * (d["amount"] / total_eligible)

        for d in drains:
            if d["amount"] < d["original_amount"] - 1e-9:
                gene = chromosome.action_genes[d["index"]]
                new_fraction = gene.amount_fraction * (d["amount"] / d["original_amount"])
                gene.amount_fraction = max(0.0, min(1.0, new_fraction))
