"""Structured event log. One Ledger instance per simulation run -- never shared."""

from typing import Optional

from src.data.enums import CurrencyCode, EventType
from src.data.schemas import SimulationEvent


class Ledger:
    def __init__(self) -> None:
        self.events: list[SimulationEvent] = []

    def log(
        self,
        timestamp: int,
        event_type: EventType,
        account_id: Optional[str] = None,
        bank_id: Optional[str] = None,
        currency: Optional[CurrencyCode] = None,
        amount: Optional[float] = None,
        description: str = "",
        **metadata,
    ) -> None:
        self.events.append(
            SimulationEvent(
                timestamp=timestamp,
                event_type=event_type,
                account_id=account_id,
                bank_id=bank_id,
                currency=currency,
                amount=amount,
                description=description,
                metadata=metadata,
            )
        )
