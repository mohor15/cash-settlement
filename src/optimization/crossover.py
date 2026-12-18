"""Crossover for the fixed-length Chromosome representation.

  - obligation_genes: independent uniform crossover -- for each obligation position
    (both parents share the same fixed order = scenario.obligations order), the child
    inherits parent A's or parent B's execute_time with 50/50 probability. Positions are
    meaningful (position i is always "obligation i"), so this can never misalign genes.

  - action_genes: single-point segment crossover, matching the design brief's example
    ([A,B,C,D] x [C,D,A,B] -> exchange a contiguous segment). A cut point k is chosen and
    child_1 = parent_a[:k] + parent_b[k:], child_2 = parent_b[:k] + parent_a[k:]. Each
    ActionGene is copied WHOLE from one parent (never field-mixed), so every gene stays
    internally consistent (our_account_id and counterparty_id always come from the same
    parent's gene) -- no partial-gene combination can create a currency mismatch.

Both children are then repaired (src/optimization/repair.py) by the caller, which is the
only place hard-constraint/structural validity is (re-)enforced.
"""

import copy
import random

from src.data.schemas import Chromosome


def crossover(
    parent_a: Chromosome, parent_b: Chromosome, rng: random.Random, child_id_a: str, child_id_b: str
) -> tuple[Chromosome, Chromosome]:
    obligations_a = []
    obligations_b = []
    for gene_a, gene_b in zip(parent_a.obligation_genes, parent_b.obligation_genes):
        if rng.random() < 0.5:
            obligations_a.append(copy.deepcopy(gene_a))
            obligations_b.append(copy.deepcopy(gene_b))
        else:
            obligations_a.append(copy.deepcopy(gene_b))
            obligations_b.append(copy.deepcopy(gene_a))

    n = len(parent_a.action_genes)
    if n >= 2:
        cut = rng.randint(1, n - 1)
    else:
        cut = 0
    actions_a = copy.deepcopy(parent_a.action_genes[:cut]) + copy.deepcopy(parent_b.action_genes[cut:])
    actions_b = copy.deepcopy(parent_b.action_genes[:cut]) + copy.deepcopy(parent_a.action_genes[cut:])

    child_a = Chromosome(chromosome_id=child_id_a, obligation_genes=obligations_a, action_genes=actions_a)
    child_b = Chromosome(chromosome_id=child_id_b, obligation_genes=obligations_b, action_genes=actions_b)
    return child_a, child_b
