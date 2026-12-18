"""Mutation operators for the fixed-length Chromosome representation.

Each obligation gene and each action gene is independently mutated with probability
`config.mutation_rate`. An obligation mutation resamples its execute_time within the
obligation's feasible window (a no-op for non-flexible obligations, which repair() pins
anyway). An action-gene mutation picks one of: toggle enabled, shift its time slot,
reamount (coarse jump), creep (fine local nudge), pair_withdraw (context-aware paired
withdrawal, see below), or resample the whole gene (which can change action type /
account / counterparty together, staying consistent because it goes through the same
`random_gene` constructor used at initialization -- never a partial field edit that
could desync account and counterparty). repair() is always run by the caller after
mutation as the final structural safety net.

reamount vs. creep: `reamount` perturbs `amount_fraction` by a coarse `uniform(-0.3,
0.3)` jump -- good for broad exploration (e.g. discovering roughly the right facility
usage level) but too wide to fine-tune an amount that needs to land close to a specific
boundary (for example, an account's minimum-threshold cutoff). `creep` perturbs the same
field by a much smaller `uniform(-0.02, 0.02)` step, giving the GA a local hill-climbing
move to refine an amount once a good broad region has already been found by reamount/
selection/elitism. Both operators coexist unchanged; creep does not replace or narrow
reamount's range.

pair_withdraw: WITHDRAW_LENDING is structurally easy to generate (random_gene() can
produce one) but economically hard to discover by pure chance, because a withdrawal only
has any effect when it references the SAME (account, facility) as an already-lent
position AND is scheduled AFTER that lend -- two independent conditions that a
context-free random draw satisfies only rarely. pair_withdraw is a guided/context-aware
mutation: it scans the OTHER genes in the same chromosome (excluding the gene currently
being mutated, so a gene can never "pair with itself") for an enabled LEND gene, picks
one at random (via rng.choice -- not always the first one found) if any exist, and
overwrites the currently-visited gene with a WITHDRAW_LENDING built by
chromosome.py::paired_withdraw_gene(), which guarantees the same account/facility and a
strictly-later time. If no compatible LEND gene exists anywhere else in the chromosome,
or the chosen LEND has no room left after it on the time grid, this is a safe no-op --
the currently-visited gene is left completely unchanged. This is purely an ADDITIONAL
operator; it does not alter what toggle/retime/reamount/creep/resample do.

Instrumentation: `mutate()` accepts an OPTIONAL `stats: PairWithdrawStats` (see
optimization/pair_withdraw_stats.py) purely for read-only diagnostics on the
pair_withdraw operator. It defaults to None, in which case every recording call below
is a no-op and the executed code path is identical to before this parameter existed --
no extra randomness consumed, no chromosome content touched, no behavior change for any
caller that doesn't pass it.
"""

import random
from typing import Optional

from src.data.enums import ActionType
from src.data.schemas import Chromosome, GAConfig, MarketScenario
from src.data.scenario import get_obligation
from src.optimization.chromosome import (
    max_time_slot,
    paired_withdraw_gene,
    random_gene,
    random_obligation_gene,
)
from src.optimization.pair_withdraw_stats import PairWithdrawStats

_CREEP_STEP = 0.02  # fine-grained local-search step width for amount_fraction, see module docstring


def mutate(
    chromosome: Chromosome,
    scenario: MarketScenario,
    config: GAConfig,
    rng: random.Random,
    stats: Optional[PairWithdrawStats] = None,
) -> Chromosome:
    for i, decision in enumerate(chromosome.obligation_genes):
        if rng.random() < config.mutation_rate:
            obligation = get_obligation(scenario, decision.obligation_id)
            chromosome.obligation_genes[i] = random_obligation_gene(scenario, rng, obligation)

    slot_cap = max_time_slot(scenario, config)
    for i, gene in enumerate(chromosome.action_genes):
        if rng.random() >= config.mutation_rate:
            continue
        op = rng.choice(["toggle", "retime", "reamount", "creep", "resample", "pair_withdraw"])
        if op == "toggle":
            gene.enabled = not gene.enabled
        elif op == "retime":
            gene.time_slot = max(0, min(slot_cap, gene.time_slot + rng.randint(-4, 4)))
        elif op == "reamount":
            gene.amount_fraction = max(0.0, min(1.0, gene.amount_fraction + rng.uniform(-0.3, 0.3)))
        elif op == "creep":
            gene.amount_fraction = max(0.0, min(1.0, gene.amount_fraction + rng.uniform(-_CREEP_STEP, _CREEP_STEP)))
        elif op == "pair_withdraw":
            if stats is not None:
                stats.record_selected()
            lend_genes = [
                g for idx, g in enumerate(chromosome.action_genes)
                if idx != i and g.enabled and g.action_type == ActionType.LEND
            ]
            if not lend_genes:
                # No compatible LEND gene elsewhere in the chromosome -- safe no-op,
                # gene i is left unchanged.
                if stats is not None:
                    stats.record_no_candidate()
            else:
                chosen_lend = rng.choice(lend_genes)
                paired = paired_withdraw_gene(chosen_lend, scenario, config, rng)
                if paired is None:
                    # A candidate LEND existed but had no room left after it -- safe
                    # no-op, gene i is left unchanged.
                    if stats is not None:
                        stats.record_no_room()
                else:
                    chromosome.action_genes[i] = paired
                    if stats is not None:
                        stats.record_created(chromosome.chromosome_id, i, paired.our_account_id, paired.counterparty_id)
        else:  # resample: replace the whole gene with a freshly generated one
            chromosome.action_genes[i] = random_gene(scenario, config, rng)

    return chromosome
