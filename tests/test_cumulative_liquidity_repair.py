"""Focused tests for chromosome.py::apply_cumulative_liquidity_repair, the new
repair()-stage pass that closes threshold breaches caused by the COMBINED effect of
multiple enabled discretionary draining actions (LEND/FX_CONVERT/TRANSFER/REPAY) on the
same account -- see repair.py's module docstring and apply_cumulative_liquidity_repair's
own docstring for the full algorithm.

All fixtures below are hand-derived against the real generate_scenario(2026) and verified
directly against the running function before being hardcoded here (same practice used
throughout tests/test_ga.py's "liquidity-aware paired_withdraw_gene()" section).

Fixed facts used throughout (acc_d_inr / lf_d / ob_inr_1, all from src/data/generator.py):
  acc_d_inr: opening_balance=$5,000,000,000, min_threshold=$1,000,000,000
  cf4: +$800,000,000 INR inflow at t=600
  ob_inr_1: $1,500,000,000, earliest=900, deadline=960, hard_cutoff=960 (flexible)
  lf_d: INR lending facility, max_amount=$2,000,000,000
  time_grid_step=15 (default), scenario.start_time=480 -> slot 8 = t=600, slot 16 = t=720,
  slot 32 = t=960.

With ob_inr_1's execute_time pinned to 960 (its only legal value equal to both deadline
and hard_cutoff) and no other discretionary action on the account, the balance available
just before settlement is opening + cf4 = $5.8B, against required = threshold +
obligation = $2.5B -- a $3.3B cushion, consumed by the fixtures below.
"""

from src.data.enums import ActionType
from src.data.generator import generate_scenario
from src.data.schemas import ActionGene, Chromosome, GAConfig, ObligationDecision
from src.optimization.chromosome import apply_cumulative_liquidity_repair

SCENARIO = generate_scenario(2026)
CONFIG = GAConfig(max_discretionary_actions=2, time_grid_step=15)


def _obligations(overrides=None):
    overrides = overrides or {}
    return [
        ObligationDecision(ob.obligation_id, overrides.get(ob.obligation_id, ob.earliest_time))
        for ob in SCENARIO.obligations
    ]


def _lend(time_slot, fraction, account="acc_d_inr", facility="lf_d", enabled=True):
    return ActionGene(enabled=enabled, action_type=ActionType.LEND, time_slot=time_slot,
                       our_account_id=account, counterparty_id=facility, amount_fraction=fraction)


def _fx(time_slot, fraction, account="acc_d_inr", dest="acc_a_usd"):
    return ActionGene(enabled=True, action_type=ActionType.FX_CONVERT, time_slot=time_slot,
                       our_account_id=account, counterparty_id=dest, amount_fraction=fraction)


def _chromosome(genes, obligation_overrides=None):
    return Chromosome("t", _obligations(obligation_overrides), genes)


def test_two_individually_safe_lends_combine_into_a_breach_and_get_trimmed():
    """Each LEND alone (0.85 * $2B = $1.7B) leaves balance = $5.8B - $1.7B = $4.1B, well
    above the $2.5B requirement -- individually safe. Combined they leave $2.4B < $2.5B,
    a $100M gap. total_eligible=$3.4B, so each is trimmed by $100M*(1.7/3.4)=$50M ->
    $1.65B -> new fraction 0.85*(1.65/1.7)=0.825 (verified against the running code)."""

    lend1, lend2 = _lend(8, 0.85), _lend(16, 0.85)
    chromosome = _chromosome([lend1, lend2], {"ob_inr_1": 960})

    apply_cumulative_liquidity_repair(chromosome, SCENARIO, CONFIG)

    assert chromosome.action_genes[0].amount_fraction == chromosome.action_genes[1].amount_fraction
    assert abs(chromosome.action_genes[0].amount_fraction - 0.825) < 1e-9
    assert chromosome.action_genes[0].enabled is True and chromosome.action_genes[1].enabled is True


def test_lend_plus_fx_convert_combine_into_a_breach_and_are_trimmed_proportionally():
    """LEND ($2.0B, fraction 1.0) + FX_CONVERT ($1.35B = 0.9 * INR's $1.5B reference
    amount) leave balance = $5.8B - $2.0B - $1.35B = $2.45B < $2.5B required, a $50M gap.
    Both action types must be recognized as draining -- not just LEND."""

    lend, fx = _lend(8, 1.0), _fx(16, 0.9)
    chromosome = _chromosome([lend, fx], {"ob_inr_1": 960})

    apply_cumulative_liquidity_repair(chromosome, SCENARIO, CONFIG)

    new_lend, new_fx = chromosome.action_genes[0].amount_fraction, chromosome.action_genes[1].amount_fraction
    assert new_lend < 1.0 and new_fx < 0.9
    # Proportional trimming reduces every contributor by the SAME percentage of its own
    # dollar amount, regardless of size -- a cleaner invariant than the exact (ugly)
    # decimal values, though those were verified too: lend=0.9850746268656716,
    # fx=0.8865671641791044.
    assert abs((new_lend / 1.0) - (new_fx / 0.9)) < 1e-9


def test_multiple_drains_with_no_breach_require_no_modification():
    """Two small LENDs ($400M each, $800M total) leave $5.0B against a $2.5B
    requirement -- nowhere near a breach. Nothing should be touched."""

    lend1, lend2 = _lend(8, 0.2), _lend(16, 0.2)
    chromosome = _chromosome([lend1, lend2], {"ob_inr_1": 960})

    apply_cumulative_liquidity_repair(chromosome, SCENARIO, CONFIG)

    assert chromosome.action_genes[0].amount_fraction == 0.2
    assert chromosome.action_genes[1].amount_fraction == 0.2


def test_exact_threshold_boundary_triggers_no_trim_but_one_dollar_over_does():
    """LEND $2.0B (fraction 1.0) + LEND $1.3B (fraction 0.65) leave balance exactly
    $5.8B - $3.3B = $2.5B == required -- check_threshold's own `balance >= min_threshold`
    boundary means this is NOT a breach, so gap must be exactly 0 and nothing trimmed.
    Adding one more dollar to the second LEND must trigger a (tiny) trim."""

    exact = _chromosome([_lend(8, 1.0), _lend(16, 0.65)], {"ob_inr_1": 960})
    apply_cumulative_liquidity_repair(exact, SCENARIO, CONFIG)
    assert exact.action_genes[0].amount_fraction == 1.0
    assert exact.action_genes[1].amount_fraction == 0.65

    one_dollar_over = _chromosome([_lend(8, 1.0), _lend(16, 0.65 + 1 / 2_000_000_000)], {"ob_inr_1": 960})
    apply_cumulative_liquidity_repair(one_dollar_over, SCENARIO, CONFIG)
    assert one_dollar_over.action_genes[0].amount_fraction < 1.0
    assert one_dollar_over.action_genes[1].amount_fraction < 0.65 + 1 / 2_000_000_000


def test_same_tick_action_is_treated_as_before_settlement_not_after():
    """A LEND at time_slot=32 (t=960) lands on the EXACT same tick as ob_inr_1's resolved
    execute_time (960). The real simulator applies actions before settlement attempts
    within a tick (see _ACTION_ORDER in simulator.py), so this LEND's draw must be
    counted as already-happened when projecting the balance available for settlement --
    proven here by it being trimmed exactly like an earlier LEND would be, not ignored as
    if it happened after settlement (which would leave both fractions unchanged)."""

    early = _lend(8, 0.9)    # t=600, strictly before the obligation
    same_tick = _lend(32, 0.9)  # t=960, the SAME tick as the obligation's settlement
    chromosome = _chromosome([early, same_tick], {"ob_inr_1": 960})

    apply_cumulative_liquidity_repair(chromosome, SCENARIO, CONFIG)

    assert chromosome.action_genes[0].amount_fraction < 0.9
    assert chromosome.action_genes[1].amount_fraction < 0.9  # same-tick gene WAS counted


def test_disabled_gene_is_never_touched_and_does_not_count_toward_the_gap():
    """A disabled LEND must never be trimmed (repair() never re-enables or otherwise
    touches a disabled gene's fields), and must not be counted as a contributing drain --
    leaving only the single enabled 0.85-fraction LEND, which alone is safe (see the
    first test above), so no trim should occur on EITHER gene."""

    enabled_lend = _lend(8, 0.85)
    disabled_lend = _lend(16, 0.85, enabled=False)
    chromosome = _chromosome([enabled_lend, disabled_lend], {"ob_inr_1": 960})

    apply_cumulative_liquidity_repair(chromosome, SCENARIO, CONFIG)

    assert chromosome.action_genes[0].amount_fraction == 0.85
    assert chromosome.action_genes[1].amount_fraction == 0.85
    assert chromosome.action_genes[1].enabled is False


def test_proportional_trim_preserves_far_more_value_than_disabling_a_gene_would():
    """Same setup as the first test ($100M gap, $3.4B combined draw). Proportional
    trimming removes only the $100M actually needed (2.9% of each gene), preserving
    97.1% of the total discretionary value -- disabling either gene outright would have
    destroyed 50% of it (and, being $1.7B vs a $100M problem, would have been a wildly
    disproportionate fix)."""

    lend1, lend2 = _lend(8, 0.85), _lend(16, 0.85)
    original_total = lend1.amount_fraction + lend2.amount_fraction
    chromosome = _chromosome([lend1, lend2], {"ob_inr_1": 960})

    apply_cumulative_liquidity_repair(chromosome, SCENARIO, CONFIG)

    new_total = chromosome.action_genes[0].amount_fraction + chromosome.action_genes[1].amount_fraction
    preserved_fraction = new_total / original_total
    assert preserved_fraction > 0.97
    assert chromosome.action_genes[0].enabled is True  # both genes survive, neither disabled
    assert chromosome.action_genes[1].enabled is True


def test_gap_larger_than_all_eligible_drains_leaves_the_uncoverable_residual_as_a_full_trim():
    """acc_a_usd opens at $0.0 against a $100M threshold (src/data/generator.py) -- it is
    already short of its own threshold before any discretionary action or obligation is
    even considered. A single small LEND ($15M, fraction 0.1 of lf_a's $150M capacity)
    cannot possibly close the gap created by ob_usd_1's $300M settlement. This residual
    is not caused by the discretionary LEND at all (fixing it would require a BORROW or
    similar funding action, out of scope for this trim-only pass) -- the fallback must
    reduce the LEND as far as it can (to ~0) and leave the gene enabled and structurally
    valid rather than disabling it or leaving an invalid chromosome, matching repair()'s
    existing convention (verified against the running code: trims fully to 0.0)."""

    tiny_lend = _lend(2, 0.1, account="acc_a_usd", facility="lf_a")
    chromosome = _chromosome([tiny_lend], {"ob_usd_1": 600})

    apply_cumulative_liquidity_repair(chromosome, SCENARIO, CONFIG)

    assert chromosome.action_genes[0].amount_fraction == 0.0
    assert chromosome.action_genes[0].enabled is True  # trimmed to nothing, never disabled
