"""Read-only, opt-in diagnostic instrumentation for the pair_withdraw mutation operator
(src/optimization/mutation.py) and the WITHDRAW_LENDING<->LEND repair invariant
(src/optimization/repair.py).

Design: a single `PairWithdrawStats` instance is created by the caller (e.g.
scripts/run_experiment.py) and threaded as an OPTIONAL `stats=` keyword argument through
`mutate()`, `repair()`, `_breed_next_generation()`, and `run_ga()`. Every call site
defaults `stats` to None, and every recording call in mutation.py/repair.py is guarded
by `if stats is not None:` -- so when no stats object is supplied (every existing call
site, every existing test), the code paths executed are byte-for-byte identical to
before this module existed: no extra randomness is consumed, no chromosome content is
touched, no operator ordering changes. This is a pure observer, never a participant.

Counting model:
  - `selected` increments once every time mutate()'s per-gene operator roll picks
    "pair_withdraw", regardless of outcome.
  - Each selected call resolves to exactly one of three mutually exclusive buckets:
    `no_candidate` (no enabled LEND gene exists elsewhere in the chromosome),
    `no_room` (a candidate LEND exists but paired_withdraw_gene() returned None -- no
    time slot left after it, or it requests nothing), or `candidate_found` (a gene was
    successfully constructed). `withdraw_created` counts the same successful-construction
    events as `candidate_found` by definition (selected = no_candidate + no_room +
    candidate_found, and candidate_found == withdraw_created) -- this equality is an
    intentional cross-check, not a bug, and is asserted by the accompanying tests.
  - `withdraw_disabled_by_repair` counts EVERY time repair()'s invariant pass disables an
    enabled WITHDRAW_LENDING gene, for the entire run, regardless of whether that gene
    was created in this same repair cycle or an earlier one.
  - `withdraw_survived_repair` is a narrower, specifically-tracked stat: of the genes
    pair_withdraw just created in a given mutate() call, how many are STILL enabled after
    the very next repair() call on that same chromosome (correlated via
    `chromosome_id`, which is unique for the lifetime of a run -- see chromosome.py /
    ga_engine.py's id-generation scheme). A gene disabled in that same repair call is
    counted in `withdraw_disabled_by_repair` but not here; if it instead survives that
    call and is disabled by a LATER repair call (because a subsequent generation's
    mutation destroyed its paired LEND), that later disable is still captured in
    `withdraw_disabled_by_repair`'s running total, just not re-attributed here.
  - `by_facility` breaks down created/survived/disabled counts by (account_id,
    facility_id), to see which lending facilities actually produce withdrawals.

`count_withdrawals_by_state()` and `format_report()` are independent, stateless,
read-only helpers: the former inspects a single (typically the final winning)
Chromosome's action_genes for enabled/disabled WITHDRAW_LENDING genes; the latter
formats a PairWithdrawStats plus those two counts into the requested printable section.
Neither touches the GA loop.
"""

from dataclasses import dataclass, field

from src.data.enums import ActionType
from src.data.schemas import Chromosome


@dataclass
class PairWithdrawStats:
    selected: int = 0
    candidate_found: int = 0
    no_candidate: int = 0
    no_room: int = 0
    withdraw_created: int = 0
    withdraw_disabled_by_repair: int = 0
    withdraw_survived_repair: int = 0
    by_facility: dict = field(default_factory=dict)  # (account_id, facility_id) -> {created, survived, disabled}

    # Ephemeral, internal-only: genes created by pair_withdraw since the last time the
    # chromosome that owns them was reconciled by repair(). Never read/printed directly.
    _pending: list = field(default_factory=list, repr=False)

    def _bucket(self, key: tuple) -> dict:
        return self.by_facility.setdefault(key, {"created": 0, "survived": 0, "disabled": 0})

    def record_selected(self) -> None:
        self.selected += 1

    def record_no_candidate(self) -> None:
        self.no_candidate += 1

    def record_no_room(self) -> None:
        self.no_room += 1

    def record_created(self, chromosome_id: str, gene_index: int, account_id: str, facility_id: str) -> None:
        self.candidate_found += 1
        self.withdraw_created += 1
        self._bucket((account_id, facility_id))["created"] += 1
        self._pending.append((chromosome_id, gene_index, account_id, facility_id))

    def record_disabled_by_repair(self, account_id: str, facility_id: str) -> None:
        self.withdraw_disabled_by_repair += 1
        self._bucket((account_id, facility_id))["disabled"] += 1

    def reconcile_after_repair(self, chromosome: Chromosome) -> None:
        """Called once by repair(), after its invariant pass has finished disabling
        whatever it's going to disable for `chromosome`. Attributes each gene this
        stats object saw pair_withdraw create ON THIS CHROMOSOME (matched by
        chromosome_id -- correct even though repair() is called on multiple different
        chromosomes per generation) to survived/already-counted-as-disabled, then
        forgets those entries so a later repair() call on a DIFFERENT chromosome can't
        mistakenly re-process them. Read-only with respect to the chromosome itself."""

        remaining = []
        for chrom_id, gene_index, account_id, facility_id in self._pending:
            if chrom_id != chromosome.chromosome_id:
                remaining.append((chrom_id, gene_index, account_id, facility_id))
                continue
            gene = chromosome.action_genes[gene_index]
            if gene.enabled:
                self.withdraw_survived_repair += 1
                self._bucket((account_id, facility_id))["survived"] += 1
            # else: already counted by record_disabled_by_repair() in this same repair() call.
        self._pending = remaining


def count_withdrawals_by_state(chromosome: Chromosome) -> tuple[int, int]:
    """Read-only: (enabled_count, disabled_count) of WITHDRAW_LENDING genes currently in
    `chromosome.action_genes`. Intended for the final winning chromosome after a run."""

    enabled = sum(
        1 for g in chromosome.action_genes if g.action_type == ActionType.WITHDRAW_LENDING and g.enabled
    )
    disabled = sum(
        1 for g in chromosome.action_genes if g.action_type == ActionType.WITHDRAW_LENDING and not g.enabled
    )
    return enabled, disabled


def format_report(stats: PairWithdrawStats, final_enabled: int, final_disabled: int) -> str:
    lines = [
        "Pair-withdraw instrumentation",
        "-" * 34,
        f"pair_withdraw selected:       {stats.selected}",
        f"candidate found:              {stats.candidate_found}",
        f"no candidate:                 {stats.no_candidate}",
        f"no room:                      {stats.no_room}",
        f"withdrawals created:          {stats.withdraw_created}",
        f"survived creation repair:     {stats.withdraw_survived_repair}",
        f"disabled by repair (total):   {stats.withdraw_disabled_by_repair}",
        f"final enabled withdrawals:    {final_enabled}",
        f"final disabled withdrawals:   {final_disabled}",
    ]
    if stats.by_facility:
        lines.append("")
        lines.append("By (account, facility) -- created / survived-own-repair / disabled-total:")
        for (account_id, facility_id), counts in sorted(stats.by_facility.items()):
            lines.append(
                f"  {account_id:<12} {facility_id:<8} "
                f"created={counts['created']:<4} survived={counts['survived']:<4} disabled={counts['disabled']:<4}"
            )
    return "\n".join(lines)
