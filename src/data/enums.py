"""Enumerations shared across the cash-settlement optimizer."""

from enum import Enum


class CurrencyCode(str, Enum):
    USD = "USD"
    GBP = "GBP"
    INR = "INR"
    EUR = "EUR"
    JPY = "JPY"


class ActionType(str, Enum):
    BORROW = "BORROW"
    REPAY = "REPAY"
    LEND = "LEND"
    WITHDRAW_LENDING = "WITHDRAW_LENDING"
    TRANSFER = "TRANSFER"
    FX_CONVERT = "FX_CONVERT"
    SETTLE = "SETTLE"
    HOLD = "HOLD"


class EventType(str, Enum):
    CASH_INFLOW = "CASH_INFLOW"
    CASH_OUTFLOW = "CASH_OUTFLOW"
    BORROWED = "BORROWED"
    BORROW_REPAID = "BORROW_REPAID"
    LENT = "LENT"
    LENDING_REPAID = "LENDING_REPAID"
    TRANSFER = "TRANSFER"
    FX_CONVERSION = "FX_CONVERSION"
    SETTLEMENT_RELEASED = "SETTLEMENT_RELEASED"
    SETTLEMENT_BLOCKED = "SETTLEMENT_BLOCKED"
    THRESHOLD_BREACH = "THRESHOLD_BREACH"
    PENALTY_APPLIED = "PENALTY_APPLIED"
    CUTOFF_REACHED = "CUTOFF_REACHED"
    LIQUIDITY_SHORTAGE = "LIQUIDITY_SHORTAGE"
    ACTION_REJECTED = "ACTION_REJECTED"
    MARKET_EVENT = "MARKET_EVENT"
    # --- realism-constraint event (only ever emitted when the corresponding
    #     MarketScenario.realism.* flag is enabled; see src/data/schemas.py::RealismConfig).
    #     Rejections for realism reasons (intraday-draw / counterparty-exposure / FX-notional)
    #     reuse the existing ACTION_REJECTED event, with a distinguishing metadata `reason`,
    #     so they flow through the fitness `number_of_rejected_actions` penalty and the
    #     classify_actions no-op accounting exactly like a facility-capacity rejection. ---
    FUNDS_AVAILABLE = "FUNDS_AVAILABLE"  # a deferred BORROW draw-down / FX settlement matured and credited


class ObligationStatus(str, Enum):
    PENDING = "PENDING"
    SETTLED = "SETTLED"
    BLOCKED = "BLOCKED"
    UNFUNDED_AT_CUTOFF = "UNFUNDED_AT_CUTOFF"


class EscalationStatus(str, Enum):
    """Outcome of the deterministic Escalation / Human-in-the-Loop gate
    (src/agents/escalation_gate.py). Severity order is CLEAR < WARNING < ESCALATE
    < CRITICAL -- use `EscalationStatus.rank` / `worst_of()` rather than comparing
    the enum members directly (str-Enum comparison is by value, not severity)."""

    CLEAR = "CLEAR"
    WARNING = "WARNING"
    ESCALATE = "ESCALATE"
    CRITICAL = "CRITICAL"

    @property
    def rank(self) -> int:
        return _ESCALATION_RANK[self]

    @staticmethod
    def worst_of(statuses) -> "EscalationStatus":
        """Highest severity in `statuses`; CLEAR when empty."""
        worst = EscalationStatus.CLEAR
        for s in statuses:
            if s.rank > worst.rank:
                worst = s
        return worst


_ESCALATION_RANK = {
    EscalationStatus.CLEAR: 0,
    EscalationStatus.WARNING: 1,
    EscalationStatus.ESCALATE: 2,
    EscalationStatus.CRITICAL: 3,
}
