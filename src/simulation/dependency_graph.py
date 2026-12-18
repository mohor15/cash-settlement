"""Obligation dependency DAG. Kept intentionally simple: a settlement obligation is
executable only once every obligation it depends_on has actually been SETTLED, regardless
of what order the chromosome's plan tries to execute them in."""

from src.data.enums import ObligationStatus
from src.data.schemas import CashState, SettlementObligation


def is_executable(obligation: SettlementObligation, state: CashState) -> bool:
    return all(
        state.obligation_status.get(dep_id) == ObligationStatus.SETTLED
        for dep_id in obligation.depends_on
    )
