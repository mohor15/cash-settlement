"""Tournament selection.

Given the current population's ordering keys, `tournament_select` samples
`tournament_size` individuals uniformly at random (with replacement, across calls) and
returns the index of the best among them. Called repeatedly by the GA engine to pick
parents for crossover -- elitism (see ga_engine.py) is handled separately by copying the
top `elite_count` chromosomes directly into the next generation before any tournament
selection happens, e.g. with population keys [A=97, B=94, C=91, D=88] and elite_count=2,
A and B survive automatically and every other slot in the next generation is filled via
tournament selection (which A and B can also win and be selected into again, exactly like
any other parent).

`key_values[i]` is whatever ordering value the caller supplies for chromosome `i`:
GA v1 passes `[fr.fitness]` (floats); GA v2 economic mode passes the feasibility-first /
P&L `rank_key` tuples (also totally ordered). The logic is identical either way -- a
plain `max` over the sampled indices.
"""

import random


def tournament_select(key_values: list, tournament_size: int, rng: random.Random) -> int:
    n = len(key_values)
    tournament_size = max(1, min(tournament_size, n))
    contenders = rng.sample(range(n), tournament_size)
    return max(contenders, key=lambda i: key_values[i])
