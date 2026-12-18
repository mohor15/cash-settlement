"""Repairs a Chromosome in place after crossover/mutation so it always decodes to a
STRUCTURALLY valid plan and never lets a hard timing constraint be violated by
construction:

  - every obligation's execute_time is clamped back into [earliest_time,
    min(deadline, hard_cutoff)], and pinned to earliest_time for non-flexible
    obligations, so the GA can never even attempt to schedule a settlement outside its
    feasible/legal window.
  - every action gene's time_slot and amount_fraction are clamped into range.
  - any action gene that references a nonexistent or currency-mismatched
    facility/account (which crossover can produce by combining a gene's account from
    one parent with a counterparty from another) is neutralized (`enabled = False`)
    rather than causing the whole chromosome to be rejected.
  - any enabled WITHDRAW_LENDING gene whose paired LEND gene (same our_account_id and
    counterparty_id/facility) is no longer present and enabled elsewhere in the
    chromosome is neutralized (`enabled = False`) too. optimization/mutation.py's
    pair_withdraw operator only guarantees this account/facility match at the moment it
    creates a WITHDRAW_LENDING gene -- crossover's positional segment swap can send the
    two paired genes to different children, and a later, unrelated mutation can disable
    or resample the LEND gene's own slot, leaving the withdrawal stranded with no
    possible source of funds. Re-deriving (rather than persistently tracking) this
    invariant here, every time repair() already runs, closes that gap without adding any
    new chromosome field or touching crossover/mutation.
  - any CUMULATIVE threshold breach caused by two or more enabled discretionary draining
    actions (LEND/FX_CONVERT/TRANSFER/REPAY) combining on the same account ahead of a
    later obligation/outflow -- each individually may look safe, but crossover/mutation
    can freely combine independently-generated actions that were never checked against
    each other (random_gene() and the reamount/creep/resample operators are, and remain,
    entirely chromosome-unaware -- see optimization/chromosome.py's module docstring).
    Closed via chromosome.py::apply_cumulative_liquidity_repair, which proportionally
    trims just enough amount_fraction off the contributing genes to remove the breach,
    preserving as much of each action's value as possible rather than disabling it
    outright. See that function's docstring for the exact algorithm and why it does not
    duplicate the simulator.

Economic feasibility beyond the cumulative-liquidity check above (facility capacity, or
whether a paired LEND will actually execute at runtime) is intentionally NOT enforced
here -- see chromosome.py's module docstring for why that is safe to leave to the
simulator.

Instrumentation: `repair()` accepts an OPTIONAL `stats: PairWithdrawStats` (see
optimization/pair_withdraw_stats.py) purely for read-only diagnostics on the
WITHDRAW_LENDING<->LEND invariant above. It defaults to None, in which case every
recording call below is a no-op and the executed code path -- including which genes get
disabled and why -- is identical to before this parameter existed.
"""

from typing import Optional

from src.data.enums import ActionType
from src.data.schemas import Chromosome, GAConfig, MarketScenario
from src.data.scenario import effective_release_deadline, get_obligation
from src.optimization.chromosome import apply_cumulative_liquidity_repair, max_time_slot, validate_gene
from src.optimization.pair_withdraw_stats import PairWithdrawStats

_MIN_ECONOMIC_FRACTION = 1e-6  # below this, decode() produces an amount with no real
# economic effect (see chromosome.py::_decode_gene) -- such a gene is a no-op, not a
# genuine discretionary choice.


def repair(
    chromosome: Chromosome, scenario: MarketScenario, config: GAConfig, stats: Optional[PairWithdrawStats] = None
) -> Chromosome:
    for decision in chromosome.obligation_genes:
        obligation = get_obligation(scenario, decision.obligation_id)
        if not obligation.flexible:
            decision.execute_time = obligation.earliest_time
            continue
        lo = obligation.earliest_time
        # effective_release_deadline == min(deadline, hard_cutoff), tightened to
        # rail_cutoff only when realism.enable_payment_rail_cutoffs is on -- so the GA
        # can never even attempt to release a payment after its rail cutoff (constraint
        # 2). Identical to the previous bound when rail cutoffs are disabled.
        hi = max(lo, effective_release_deadline(scenario, obligation))
        decision.execute_time = max(lo, min(decision.execute_time, hi))

    slot_cap = max_time_slot(scenario, config)
    for gene in chromosome.action_genes:
        gene.amount_fraction = max(0.0, min(1.0, gene.amount_fraction))
        gene.time_slot = max(0, min(gene.time_slot, slot_cap))
        if gene.enabled and not validate_gene(gene, scenario):
            gene.enabled = False

    # Chromosome-level invariant: an enabled WITHDRAW_LENDING gene must still have a
    # matching enabled LEND gene (same account + facility) somewhere in the chromosome.
    # A gene can never match itself here since its own action_type is WITHDRAW_LENDING,
    # not LEND, so it can never appear in `lend_pairs`. A disabled LEND contributes
    # nothing to `lend_pairs`, so it can't satisfy the invariant either. A `set` collapses
    # duplicates, so any one matching enabled LEND is sufficient.
    lend_pairs = {
        (gene.our_account_id, gene.counterparty_id)
        for gene in chromosome.action_genes
        if gene.enabled and gene.action_type == ActionType.LEND
    }
    for gene in chromosome.action_genes:
        if gene.enabled and gene.action_type == ActionType.WITHDRAW_LENDING:
            if (gene.our_account_id, gene.counterparty_id) not in lend_pairs:
                gene.enabled = False
                if stats is not None:
                    stats.record_disabled_by_repair(gene.our_account_id, gene.counterparty_id)

    # Chromosome-level economic pass: trim (never disable) any combination of enabled
    # draining genes on the same account that would otherwise breach a future threshold.
    # Must run after the invariant pass above so a surviving WITHDRAW_LENDING gene is
    # already correctly resolved (enabled/disabled) before it is counted as an offsetting
    # inflow inside apply_cumulative_liquidity_repair.
    apply_cumulative_liquidity_repair(chromosome, scenario, config)

    # Final cleanup: an enabled gene whose amount decodes to ~0 has no real economic
    # effect (see chromosome.py::_decode_gene) -- disable it rather than let a
    # zero-effect action survive as a no-op. Runs last so it also catches any gene
    # apply_cumulative_liquidity_repair's own fallback trimmed down to ~0.
    for gene in chromosome.action_genes:
        if gene.enabled and gene.amount_fraction < _MIN_ECONOMIC_FRACTION:
            gene.enabled = False

    if stats is not None:
        stats.reconcile_after_repair(chromosome)

    return chromosome
