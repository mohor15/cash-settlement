"""Small helpers around the event/timeline data produced during a simulation run."""

from src.data.enums import EventType
from src.data.schemas import CashFlow
from src.simulation.ledger import Ledger


def log_cash_flow(ledger: Ledger, cash_flow: CashFlow) -> None:
    event_type = EventType.CASH_INFLOW if cash_flow.amount >= 0 else EventType.CASH_OUTFLOW
    ledger.log(
        cash_flow.time, event_type, account_id=cash_flow.account_id, currency=cash_flow.currency,
        amount=abs(cash_flow.amount), description=cash_flow.description or cash_flow.flow_id,
        flow_id=cash_flow.flow_id,
    )


def snapshot_balances(balances: dict) -> dict:
    return dict(balances)
