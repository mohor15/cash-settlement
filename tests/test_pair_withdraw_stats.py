"""Focused tests for the read-only pair_withdraw/repair() instrumentation
(src/optimization/pair_withdraw_stats.py). These tests exercise the counters directly;
they do not modify or weaken the WITHDRAW_LENDING<->LEND repair invariant itself (see
tests/test_ga.py for that invariant's own correctness tests, all left unmodified)."""

import random

from src.data.enums import ActionType
from src.data.generator import generate_scenario
from src.data.schemas import ActionGene, GAConfig
from src.optimization.chromosome import max_time_slot, random_chromosome
from src.optimization.ga_engine import run_ga
from src.optimization.mutation import mutate
from src.optimization.pair_withdraw_stats import PairWithdrawStats, count_withdrawals_by_state, format_report
from src.optimization.repair import repair


def _small_config(**overrides):
    base = dict(population_size=16, generations=4, elite_count=2, tournament_size=3,
                mutation_rate=0.3, crossover_rate=0.8, random_seed=3,
                parallel_evaluation=False, max_discretionary_actions=6)
    base.update(overrides)
    return GAConfig(**base)


def _hold_gene(account_id):
    return ActionGene(enabled=False, action_type=ActionType.HOLD, time_slot=0,
                       our_account_id=account_id, counterparty_id=account_id, amount_fraction=0.0)


class _ForceOpRandom(random.Random):
    """Same technique as tests/test_ga.py's helper of the same shape: forces mutate()'s
    per-gene operator choice to a specific value while delegating every other random
    call normally. Kept as a separate, self-contained copy here rather than imported
    from test_ga.py, so this test module has no cross-test-file coupling."""

    def __init__(self, seed, forced_op):
        super().__init__(seed)
        self._forced_op = forced_op

    def choice(self, seq):
        seq_list = list(seq)
        if "creep" in seq_list and "reamount" in seq_list:
            return self._forced_op
        return super().choice(seq_list)


# --- mutate()-side counters ----------------------------------------------------------#


def test_selected_and_no_candidate_are_recorded_when_no_lend_exists():
    """Two genes, mutation_rate=1.0 -> pair_withdraw is forced on BOTH. Neither gene is
    ever a LEND, so both selections must resolve to no_candidate."""

    s = generate_scenario(2026)
    config = _small_config(max_discretionary_actions=2, mutation_rate=1.0)
    stats = PairWithdrawStats()
    rng = _ForceOpRandom(71, "pair_withdraw")

    chromosome = random_chromosome(s, config, rng, "pw-nocand")
    chromosome.action_genes[0] = ActionGene(enabled=True, action_type=ActionType.TRANSFER, time_slot=5,
                                             our_account_id="acc_a_usd", counterparty_id="acc_b_usd",
                                             amount_fraction=0.3)
    chromosome.action_genes[1] = _hold_gene("acc_a_usd")

    mutate(chromosome, s, config, rng, stats=stats)

    assert stats.selected == 2
    assert stats.no_candidate == 2
    assert stats.no_room == 0
    assert stats.candidate_found == 0
    assert stats.withdraw_created == 0


def test_no_room_is_recorded_when_the_only_candidate_lend_has_no_time_left():
    """gene[0] = an enabled LEND already at the last time slot. gene[1] = a placeholder.
    With mutation_rate=1.0, gene[0]'s own attempt finds no OTHER LEND (no_candidate),
    then gene[1]'s attempt finds gene[0] as a candidate but paired_withdraw_gene()
    returns None because there's no room after it (no_room)."""

    s = generate_scenario(2026)
    config = _small_config(max_discretionary_actions=2, mutation_rate=1.0)
    slot_cap = max_time_slot(s, config)
    stats = PairWithdrawStats()
    rng = _ForceOpRandom(72, "pair_withdraw")

    chromosome = random_chromosome(s, config, rng, "pw-noroom")
    chromosome.action_genes[0] = ActionGene(enabled=True, action_type=ActionType.LEND, time_slot=slot_cap,
                                             our_account_id="acc_d_inr", counterparty_id="lf_d",
                                             amount_fraction=0.5)
    chromosome.action_genes[1] = _hold_gene("acc_d_inr")

    mutate(chromosome, s, config, rng, stats=stats)

    assert stats.selected == 2
    assert stats.no_candidate == 1
    assert stats.no_room == 1
    assert stats.candidate_found == 0
    assert stats.withdraw_created == 0
    # The gene that had no room is left completely unchanged.
    assert chromosome.action_genes[1].action_type == ActionType.HOLD


def test_candidate_found_and_created_are_recorded_on_success():
    """gene[0] = a good enabled LEND with plenty of room. gene[1] = a placeholder that
    successfully becomes the paired WITHDRAW_LENDING."""

    s = generate_scenario(2026)
    config = _small_config(max_discretionary_actions=2, mutation_rate=1.0)
    stats = PairWithdrawStats()
    rng = _ForceOpRandom(73, "pair_withdraw")

    # acc_a_usd/lf_b at slot 8 (10:00) has a genuine future liquidity gap (ob_usd_2
    # shortly after) under the liquidity-aware paired_withdraw_gene() -- unlike
    # acc_d_inr/lf_d, which is so over-collateralized in this scenario that it never
    # projects a gap (see tests/test_ga.py's fixture notes).
    chromosome = random_chromosome(s, config, rng, "pw-success")
    chromosome.action_genes[0] = ActionGene(enabled=True, action_type=ActionType.LEND, time_slot=8,
                                             our_account_id="acc_a_usd", counterparty_id="lf_b",
                                             amount_fraction=0.3)
    chromosome.action_genes[1] = _hold_gene("acc_a_usd")

    mutate(chromosome, s, config, rng, stats=stats)

    assert stats.selected == 2
    assert stats.no_candidate == 1  # gene[0]'s own attempt (no OTHER lend)
    assert stats.no_room == 0
    assert stats.candidate_found == 1  # gene[1]'s attempt, pairing with gene[0]
    assert stats.withdraw_created == 1
    assert stats.candidate_found == stats.withdraw_created  # intentional cross-check invariant
    assert chromosome.action_genes[1].action_type == ActionType.WITHDRAW_LENDING
    assert stats.by_facility[("acc_a_usd", "lf_b")]["created"] == 1


def test_selected_equals_sum_of_the_three_outcome_buckets():
    s = generate_scenario(2026)
    config = _small_config(max_discretionary_actions=2, mutation_rate=1.0)
    stats = PairWithdrawStats()
    rng = _ForceOpRandom(74, "pair_withdraw")

    chromosome = random_chromosome(s, config, rng, "pw-invariant")
    chromosome.action_genes[0] = ActionGene(enabled=True, action_type=ActionType.LEND, time_slot=5,
                                             our_account_id="acc_d_inr", counterparty_id="lf_d",
                                             amount_fraction=0.5)
    chromosome.action_genes[1] = _hold_gene("acc_d_inr")

    mutate(chromosome, s, config, rng, stats=stats)

    assert stats.selected == stats.no_candidate + stats.no_room + stats.candidate_found


# --- repair()-side counters -----------------------------------------------------------#


def test_created_withdrawal_survives_its_own_creation_repair_when_pairing_is_valid():
    s = generate_scenario(2026)
    config = _small_config(max_discretionary_actions=2, mutation_rate=1.0)
    stats = PairWithdrawStats()
    rng = _ForceOpRandom(75, "pair_withdraw")

    chromosome = random_chromosome(s, config, rng, "pw-survive")
    chromosome.action_genes[0] = ActionGene(enabled=True, action_type=ActionType.LEND, time_slot=8,
                                             our_account_id="acc_a_usd", counterparty_id="lf_b",
                                             amount_fraction=0.3)
    chromosome.action_genes[1] = _hold_gene("acc_a_usd")

    mutate(chromosome, s, config, rng, stats=stats)
    repair(chromosome, s, config, stats=stats)

    assert chromosome.action_genes[1].enabled is True
    assert stats.withdraw_survived_repair == 1
    assert stats.withdraw_disabled_by_repair == 0
    assert stats.by_facility[("acc_a_usd", "lf_b")]["survived"] == 1


def test_created_withdrawal_disabled_in_same_repair_call_when_orphaned():
    """Directly exercises repair()'s reconciliation logic for the case the earlier
    diagnosis turn was built around: a WITHDRAW_LENDING gene freshly created by
    pair_withdraw (registered here via the same stats.record_created() call mutate()
    itself makes) but with NO matching enabled LEND anywhere in the chromosome. The
    invariant pass must disable it, and reconciliation must NOT count it as survived --
    both events attributed within this single repair() call, none left in `_pending`
    afterward."""

    s = generate_scenario(2026)
    config = _small_config(max_discretionary_actions=2)
    stats = PairWithdrawStats()

    chromosome = random_chromosome(s, config, random.Random(78), "pw-orphan")
    chromosome.action_genes[0] = _hold_gene("acc_d_inr")
    withdrawal = ActionGene(enabled=True, action_type=ActionType.WITHDRAW_LENDING, time_slot=10,
                             our_account_id="acc_d_inr", counterparty_id="lf_d", amount_fraction=0.2)
    chromosome.action_genes[1] = withdrawal
    # No LEND gene anywhere -- simulates pair_withdraw having created this gene at some
    # earlier point whose paired LEND is now gone (the exact scenario repair() exists to
    # catch), registered the same way mutate()'s pair_withdraw branch would.
    stats.record_created(chromosome.chromosome_id, 1, "acc_d_inr", "lf_d")

    repair(chromosome, s, config, stats=stats)

    assert chromosome.action_genes[1].enabled is False
    assert stats.withdraw_survived_repair == 0
    assert stats.withdraw_disabled_by_repair == 1
    assert stats._pending == []  # reconciled and forgotten, not left dangling


def test_withdrawal_survives_creation_repair_then_a_later_repair_disables_it_when_lend_disappears():
    """Distinguishes 'disabled at creation' from 'survived creation, disabled later' --
    the latter simulates a subsequent generation's mutation destroying the paired LEND,
    followed by that generation's own repair() call."""

    s = generate_scenario(2026)
    config = _small_config(max_discretionary_actions=2, mutation_rate=1.0)
    stats = PairWithdrawStats()
    rng = _ForceOpRandom(77, "pair_withdraw")

    chromosome = random_chromosome(s, config, rng, "pw-later-kill")
    chromosome.action_genes[0] = ActionGene(enabled=True, action_type=ActionType.LEND, time_slot=8,
                                             our_account_id="acc_a_usd", counterparty_id="lf_b",
                                             amount_fraction=0.3)
    chromosome.action_genes[1] = _hold_gene("acc_a_usd")

    mutate(chromosome, s, config, rng, stats=stats)
    repair(chromosome, s, config, stats=stats)
    assert stats.withdraw_survived_repair == 1
    assert stats.withdraw_disabled_by_repair == 0

    # A later generation's mutation disables the paired LEND (simulated directly here).
    chromosome.action_genes[0].enabled = False
    repair(chromosome, s, config, stats=stats)

    assert chromosome.action_genes[1].enabled is False
    assert stats.withdraw_survived_repair == 1  # unchanged -- already attributed at creation time
    assert stats.withdraw_disabled_by_repair == 1  # the later disable is still counted


def test_pending_creations_are_isolated_per_chromosome_across_interleaved_calls():
    """Mirrors ga_engine.py's real call order (mutate(a), mutate(b), repair(a),
    repair(b)) to prove reconciliation only ever consumes entries belonging to the
    chromosome repair() is currently called on, never a sibling child's."""

    s = generate_scenario(2026)
    config = _small_config(max_discretionary_actions=2, mutation_rate=1.0)
    stats = PairWithdrawStats()

    rng_a = _ForceOpRandom(81, "pair_withdraw")
    chrom_a = random_chromosome(s, config, rng_a, "child-a")
    chrom_a.action_genes[0] = ActionGene(enabled=True, action_type=ActionType.LEND, time_slot=8,
                                          our_account_id="acc_a_usd", counterparty_id="lf_b", amount_fraction=0.3)
    chrom_a.action_genes[1] = _hold_gene("acc_a_usd")

    rng_b = _ForceOpRandom(82, "pair_withdraw")
    chrom_b = random_chromosome(s, config, rng_b, "child-b")
    chrom_b.action_genes[0] = ActionGene(enabled=True, action_type=ActionType.LEND, time_slot=5,
                                          our_account_id="acc_a_usd", counterparty_id="lf_a", amount_fraction=0.5)
    chrom_b.action_genes[1] = _hold_gene("acc_a_usd")

    mutate(chrom_a, s, config, rng_a, stats=stats)
    mutate(chrom_b, s, config, rng_b, stats=stats)
    assert stats.withdraw_created == 2
    assert len(stats._pending) == 2  # neither chromosome has been repaired yet

    repair(chrom_a, s, config, stats=stats)
    assert chrom_a.action_genes[1].enabled is True
    assert stats.withdraw_survived_repair == 1
    assert len(stats._pending) == 1  # only child-b's entry remains pending

    repair(chrom_b, s, config, stats=stats)
    assert chrom_b.action_genes[1].enabled is True
    assert stats.withdraw_survived_repair == 2
    assert len(stats._pending) == 0


# --- final-chromosome / formatting helpers --------------------------------------------#


def test_count_withdrawals_by_state():
    s = generate_scenario(2026)
    config = _small_config(max_discretionary_actions=4)
    rng = random.Random(90)
    chromosome = random_chromosome(s, config, rng, "count-test")
    chromosome.action_genes[0] = ActionGene(enabled=True, action_type=ActionType.WITHDRAW_LENDING, time_slot=1,
                                             our_account_id="acc_d_inr", counterparty_id="lf_d",
                                             amount_fraction=0.1)
    chromosome.action_genes[1] = ActionGene(enabled=True, action_type=ActionType.WITHDRAW_LENDING, time_slot=2,
                                             our_account_id="acc_a_usd", counterparty_id="lf_a",
                                             amount_fraction=0.1)
    chromosome.action_genes[2] = ActionGene(enabled=False, action_type=ActionType.WITHDRAW_LENDING, time_slot=3,
                                             our_account_id="acc_a_usd", counterparty_id="lf_a",
                                             amount_fraction=0.1)
    chromosome.action_genes[3] = ActionGene(enabled=True, action_type=ActionType.LEND, time_slot=4,
                                             our_account_id="acc_d_inr", counterparty_id="lf_d",
                                             amount_fraction=0.1)

    enabled, disabled = count_withdrawals_by_state(chromosome)
    assert enabled == 2
    assert disabled == 1


def test_format_report_contains_all_expected_fields_and_facility_breakdown():
    stats = PairWithdrawStats()
    stats.selected = 5
    stats.candidate_found = 2
    stats.no_candidate = 2
    stats.no_room = 1
    stats.withdraw_created = 2
    stats.withdraw_survived_repair = 1
    stats.withdraw_disabled_by_repair = 1
    stats.by_facility[("acc_d_inr", "lf_d")] = {"created": 2, "survived": 1, "disabled": 1}

    text = format_report(stats, final_enabled=1, final_disabled=1)

    assert "Pair-withdraw instrumentation" in text
    assert "pair_withdraw selected:       5" in text
    assert "candidate found:              2" in text
    assert "no candidate:                 2" in text
    assert "no room:                      1" in text
    assert "withdrawals created:          2" in text
    assert "survived creation repair:     1" in text
    assert "disabled by repair (total):   1" in text
    assert "final enabled withdrawals:    1" in text
    assert "final disabled withdrawals:   1" in text
    assert "acc_d_inr" in text and "lf_d" in text


def test_format_report_omits_facility_breakdown_when_empty():
    stats = PairWithdrawStats()
    text = format_report(stats, final_enabled=0, final_disabled=0)
    assert "By (account, facility)" not in text


# --- non-interference with GA results --------------------------------------------------#


def test_passing_stats_does_not_change_ga_results():
    """Instrumentation must be purely observational: running the GA with a stats object
    threaded through must produce byte-identical fitness to running it without one."""

    s = generate_scenario(2026)
    config = _small_config(population_size=20, generations=5)

    result_without = run_ga(s, config)
    result_with = run_ga(s, config, stats=PairWithdrawStats())

    assert result_without.best_fitness_result.fitness == result_with.best_fitness_result.fitness
