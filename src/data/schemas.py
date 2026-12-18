"""Core dataclasses / data model for the Cash Settlement Optimizer.

Time convention: all timestamps are integer minutes since midnight (0-1439) of the
single trading day being modeled. This keeps the simulator deterministic and trivially
picklable/serializable across process-pool workers (no timezone/datetime edge cases).

Money convention: all amounts are plain floats in a single reporting currency's minor
unit is NOT assumed -- each amount is denominated in its own `currency` field. FX
conversion is the only place amounts cross currencies, via `fx_engine`.

Rate convention: borrowing/lending rates and transfer/FX costs are expressed in basis
points (bps) and applied as a FLAT intraday fee on the notional (cost = amount * bps /
10000), not annualized -- this matches the "borrow at 2 bps" framing in the business
scenario and keeps the model simple for a single trading day.

Scenario-side objects (Currency ... CutoffRule, MarketScenario) are frozen dataclasses:
once `generate_scenario()` produces a MarketScenario it must never be mutated, and the
same instance (or an equivalent deep copy after pickling to a worker process) is reused
for every chromosome evaluation. Simulation-side objects (CashState, events, results,
chromosome, plan) are regular mutable dataclasses that are constructed fresh, once per
simulation run, and never shared across concurrent evaluations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from src.data.enums import ActionType, CurrencyCode, EventType, ObligationStatus

Minutes = int


# --------------------------------------------------------------------------- #
# Scenario-side (frozen / immutable once generated)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class RealismConfig:
    """Master on/off switches for the optional "industrial realism" constraints.

    Every flag defaults to False. When a flag is False, the simulator/decoder/validator
    behave EXACTLY as before this config existed -- the corresponding new fields on
    BorrowingFacility / FXRate / SettlementObligation / MarketScenario are simply never
    read. `generate_scenario(seed)` (no `realism=` argument) attaches a default
    all-False RealismConfig and no new field values, so the demo scenario and every
    existing test/report is byte-for-byte unchanged.

    Flags (each maps to one of the five constraints):
      1. enable_processing_delays   -- BORROW draw-downs and FX conversions credit the
                                       destination only after their configured delay
                                       (BorrowingFacility.processing_delay_minutes /
                                       FXRate.settlement_delay_minutes).
      2. enable_payment_rail_cutoffs -- an obligation must be RELEASED at or before its
                                       SettlementObligation.rail_cutoff, else it goes
                                       UNFUNDED_AT_CUTOFF (reuses the existing sticky
                                       hard-constraint path).
      3. enable_borrow_draw_limits  -- BorrowingFacility.max_intraday_draw caps the
                                       cumulative principal drawn from one facility across
                                       the day.
      4. enable_counterparty_limits -- MarketScenario.counterparty_limits caps aggregate
                                       outstanding (borrow-from + lend-to) exposure per bank.
      5. enable_fx_notional_limits  -- FXRate.max_notional caps the source amount of any
                                       single FX conversion on that route.
    """

    enable_processing_delays: bool = False
    enable_payment_rail_cutoffs: bool = False
    enable_borrow_draw_limits: bool = False
    enable_counterparty_limits: bool = False
    enable_fx_notional_limits: bool = False

    @property
    def any_enabled(self) -> bool:
        return (
            self.enable_processing_delays
            or self.enable_payment_rail_cutoffs
            or self.enable_borrow_draw_limits
            or self.enable_counterparty_limits
            or self.enable_fx_notional_limits
        )


@dataclass(frozen=True)
class CounterpartyLimit:
    """A configurable aggregate exposure ceiling for one bank (counterparty).

    `max_exposure` is compared against `outstanding borrow principal FROM this bank's
    facilities + outstanding lend principal TO this bank's facilities` -- a deliberately
    simple gross-position measure (see src/rules/counterparty_rules.py). Only consulted
    when `MarketScenario.realism.enable_counterparty_limits` is True.
    """

    bank_id: str
    max_exposure: float


@dataclass(frozen=True)
class Currency:
    code: CurrencyCode
    name: str


@dataclass(frozen=True)
class Bank:
    bank_id: str
    name: str


@dataclass(frozen=True)
class BankAccount:
    account_id: str
    bank_id: str
    currency: CurrencyCode
    opening_balance: float
    min_threshold: float
    threshold_penalty_rate_bps: float  # penalty on shortfall amount, in bps, per breach check


@dataclass(frozen=True)
class CashFlow:
    flow_id: str
    account_id: str
    currency: CurrencyCode
    amount: float  # positive = inflow, negative = outflow
    time: Minutes
    description: str = ""


@dataclass(frozen=True)
class SettlementObligation:
    obligation_id: str
    account_id: str
    currency: CurrencyCode
    amount: float  # positive = outgoing payment obligation
    earliest_time: Minutes
    deadline: Minutes
    hard_cutoff: Minutes
    priority: int  # lower = higher priority
    flexible: bool  # if False, must execute at earliest_time exactly (no discretion)
    depends_on: tuple[str, ...] = field(default_factory=tuple)
    # Payment-rail / operational release cutoff (constraint 2). Distinct from `deadline`
    # (when the payment should ideally be done) and `hard_cutoff` / the currency
    # CutoffRule (when settlement is physically impossible): `rail_cutoff` is the last
    # minute the payment can be RELEASED onto its rail and still be accepted. Only
    # consulted when MarketScenario.realism.enable_payment_rail_cutoffs is True; None
    # means "no rail constraint" (identical to today's behaviour).
    rail_cutoff: Optional[Minutes] = None


@dataclass(frozen=True)
class BorrowingFacility:
    facility_id: str
    bank_id: str
    currency: CurrencyCode
    rate_bps: float
    max_amount: float
    min_amount: float = 0.0  # also acts as the minimum single-draw size (see rules/borrowing_rules.py)
    available: bool = True
    # Constraint 3: minutes between a BORROW being executed at T and the principal
    # actually landing in the destination account (T + processing_delay_minutes). Only
    # applied when MarketScenario.realism.enable_processing_delays is True; 0 = same-tick
    # credit (today's behaviour).
    processing_delay_minutes: int = 0
    # Constraint 3: cap on CUMULATIVE principal drawn from this facility across the whole
    # trading day. Only applied when realism.enable_borrow_draw_limits is True; None =
    # unlimited (bounded only by max_amount, as today).
    max_intraday_draw: Optional[float] = None


@dataclass(frozen=True)
class LendingFacility:
    facility_id: str
    bank_id: str
    currency: CurrencyCode
    rate_bps: float  # rate paid TO us for lending to this counterparty
    max_amount: float
    min_amount: float = 0.0
    available: bool = True


@dataclass(frozen=True)
class TransferRule:
    rule_id: str
    source_account_id: str
    dest_account_id: str
    cost_flat: float
    cost_bps: float
    available: bool = True


@dataclass(frozen=True)
class FXRate:
    currency_from: CurrencyCode
    currency_to: CurrencyCode
    rate: float  # 1 unit of currency_from = `rate` units of currency_to
    cost_bps: float
    # Constraint 5: minutes between an FX_CONVERT executing at T (source debited then) and
    # the converted amount becoming usable in the destination account
    # (T + settlement_delay_minutes). Only applied when
    # realism.enable_processing_delays is True; 0 = same-tick credit (today's behaviour).
    settlement_delay_minutes: int = 0
    # Constraint 5: maximum SOURCE-currency amount permitted on this route in a single
    # FX_CONVERT. Only applied when realism.enable_fx_notional_limits is True; None =
    # unlimited (today's behaviour).
    max_notional: Optional[float] = None


@dataclass(frozen=True)
class CutoffRule:
    currency: CurrencyCode
    cutoff_time: Minutes  # after this minute, no settlement/transfer/FX in this currency


@dataclass(frozen=True)
class MarketScenario:
    scenario_id: str
    seed: int
    start_time: Minutes
    end_time: Minutes
    currencies: tuple[Currency, ...]
    banks: tuple[Bank, ...]
    accounts: tuple[BankAccount, ...]
    cash_flows: tuple[CashFlow, ...]
    obligations: tuple[SettlementObligation, ...]
    borrowing_facilities: tuple[BorrowingFacility, ...]
    lending_facilities: tuple[LendingFacility, ...]
    transfer_rules: tuple[TransferRule, ...]
    fx_rates: tuple[FXRate, ...]
    cutoff_rules: tuple[CutoffRule, ...]
    # Constraint 4: per-bank aggregate exposure ceilings. Empty tuple (default) = no
    # counterparty limits, identical to today's behaviour. Only enforced when
    # `realism.enable_counterparty_limits` is True.
    counterparty_limits: tuple[CounterpartyLimit, ...] = ()
    # Master on/off switches for all five realism constraints. Default = every flag
    # False, so a scenario built without an explicit RealismConfig is indistinguishable
    # from a pre-realism scenario throughout the whole pipeline.
    realism: RealismConfig = field(default_factory=RealismConfig)


# --------------------------------------------------------------------------- #
# Simulation-side (mutable, constructed fresh per simulation)
# --------------------------------------------------------------------------- #


@dataclass
class CashAction:
    """One discretionary decision within a CashManagementPlan."""

    action_type: ActionType
    time: Minutes
    currency: CurrencyCode
    amount: float
    source_bank_id: Optional[str] = None
    dest_bank_id: Optional[str] = None
    source_account_id: Optional[str] = None
    dest_account_id: Optional[str] = None
    facility_id: Optional[str] = None
    obligation_id: Optional[str] = None
    repayment_time: Optional[Minutes] = None


@dataclass
class ObligationDecision:
    """Chromosome-level decision for one settlement obligation."""

    obligation_id: str
    execute_time: Minutes  # must lie within [earliest_time, min(deadline, hard_cutoff)]


@dataclass
class CashManagementPlan:
    """A fully-resolved candidate strategy, ready to hand to the simulator."""

    obligation_decisions: list[ObligationDecision] = field(default_factory=list)
    actions: list[CashAction] = field(default_factory=list)


@dataclass
class BorrowPosition:
    position_id: str
    facility_id: str
    bank_id: str
    account_id: str
    currency: CurrencyCode
    principal: float
    rate_bps: float
    borrow_time: Minutes
    repaid: bool = False


@dataclass
class LendPosition:
    position_id: str
    facility_id: str
    bank_id: str
    account_id: str
    currency: CurrencyCode
    principal: float
    rate_bps: float
    lend_time: Minutes
    withdrawn: bool = False


@dataclass
class PendingCredit:
    """A credit whose cash effect is deferred to `available_time` (constraints 1/3/5).

    Created by process_borrow / process_fx_convert when a processing/settlement delay is
    configured AND realism.enable_processing_delays is True. Applied to `balances` by the
    simulator at the first timeline tick with `time >= available_time` (see
    src/simulation/simulator.py step 0), never before -- this is what stops the optimizer
    using funds ahead of their real availability. `seq` is a per-state monotonic counter
    used purely as a deterministic tie-breaker when two credits mature on the same tick.
    """

    available_time: Minutes
    account_id: str
    amount: float
    kind: str  # "BORROW_DRAWDOWN" | "FX_SETTLEMENT"
    seq: int = 0
    origin_time: Minutes = 0
    metadata: dict = field(default_factory=dict)


@dataclass
class CashState:
    """Mutable per-simulation state. Never shared across chromosome evaluations."""

    time: Minutes
    balances: dict[str, float]  # account_id -> balance
    borrow_positions: list[BorrowPosition] = field(default_factory=list)
    lend_positions: list[LendPosition] = field(default_factory=list)
    obligation_status: dict[str, ObligationStatus] = field(default_factory=dict)
    borrow_used: dict[str, float] = field(default_factory=dict)  # facility_id -> outstanding
    lend_used: dict[str, float] = field(default_factory=dict)  # facility_id -> outstanding
    # Realism-constraint state (all inert unless the matching realism.* flag is on):
    pending_credits: list[PendingCredit] = field(default_factory=list)  # deferred BORROW/FX credits
    borrow_drawn_today: dict[str, float] = field(default_factory=dict)  # facility_id -> cumulative principal drawn
    _pending_seq: int = 0  # monotonic counter feeding PendingCredit.seq


@dataclass
class SimulationEvent:
    timestamp: Minutes
    event_type: EventType
    account_id: Optional[str] = None
    bank_id: Optional[str] = None
    currency: Optional[CurrencyCode] = None
    amount: Optional[float] = None
    description: str = ""
    metadata: dict = field(default_factory=dict)


@dataclass
class SimulationResult:
    events: list[SimulationEvent]
    final_state: CashState
    balance_timeline: list[tuple[Minutes, dict[str, float]]]


@dataclass
class SimulationMetrics:
    total_borrowing_cost: float = 0.0
    total_lending_income: float = 0.0
    net_financing_cost: float = 0.0
    threshold_penalties: float = 0.0
    transfer_cost: float = 0.0
    fx_cost: float = 0.0
    liquidity_shortfall: float = 0.0
    minimum_cash_buffer: float = 0.0  # worst intraday (balance - threshold), not the final one -- see metrics.py
    peak_cash_usage: float = 0.0
    idle_cash: float = 0.0
    cash_utilization: float = 0.0
    liquidity_ratio: float = 0.0
    number_of_borrow_operations: int = 0
    number_of_lending_operations: int = 0
    number_of_transfers: int = 0
    number_of_fx_conversions: int = 0
    number_of_rejected_actions: int = 0  # discretionary actions decoded but that had no economic effect
    settlement_obligations_met: int = 0
    hard_constraint_violations: int = 0
    cutoff_violations: int = 0
    unfunded_obligations: int = 0
    final_cash_position: float = 0.0


# --------------------------------------------------------------------------- #
# GA-side
# --------------------------------------------------------------------------- #


@dataclass
class ActionGene:
    """One slot in the fixed-length discretionary action portion of a chromosome.

    `our_account_id` / `counterparty_id` meaning depends on `action_type` (see
    src/optimization/chromosome.py::decode for the exact mapping):
      BORROW            -> our_account_id receives funds; counterparty_id = borrowing facility_id
      REPAY             -> our_account_id pays from;       counterparty_id = borrowing facility_id
      LEND              -> our_account_id lends from;       counterparty_id = lending facility_id
      WITHDRAW_LENDING  -> our_account_id receives funds;   counterparty_id = lending facility_id
      TRANSFER          -> our_account_id is the source;    counterparty_id = destination account_id
      FX_CONVERT        -> our_account_id is the source;    counterparty_id = destination account_id
    Currency is not stored on the gene -- it is always derived from `our_account_id` at
    decode time, so a gene can never encode a currency inconsistent with its account.
    """

    enabled: bool
    action_type: ActionType
    time_slot: int  # index into a discretized time grid, resolved at decode time
    our_account_id: str
    counterparty_id: str
    amount_fraction: float  # 0..1, fraction of max feasible amount at decode time


@dataclass
class Chromosome:
    chromosome_id: str
    obligation_genes: list[ObligationDecision]
    action_genes: list[ActionGene]


@dataclass
class GAConfig:
    population_size: int = 60
    generations: int = 40
    elite_count: int = 4
    tournament_size: int = 3
    mutation_rate: float = 0.15
    crossover_rate: float = 0.8
    random_seed: int = 42
    parallel_evaluation: bool = True
    max_workers: Optional[int] = None
    max_discretionary_actions: int = 12
    time_grid_step: int = 15  # minutes between decodable action time slots
    hard_violation_penalty: float = 1_000_000.0


@dataclass(frozen=True)
class RiskGateConfig:
    """All configurable thresholds for the deterministic Escalation / Human-in-the-Loop
    gate (src/agents/escalation_gate.py). Frozen and plain-data: the gate is a pure
    function of (SimulationMetrics, ValidationReport, RiskGateConfig) with no RNG, clock,
    LLM, or simulation. Every threshold lives here -- no policy constant is scattered
    elsewhere.

    Defaults are deliberately conservative: a strategy that merely borrows, converts FX,
    pays ordinary financing cost, uses most of a facility, incurs a small threshold
    penalty, has one harmless no-op action, or simply differs from the baseline does NOT
    escalate. Escalation is reserved for materially problematic behaviour.

    Economic outcome (see escalation_gate.economic_outcome): by default the aggregate
    financing/FX P&L = total_lending_income - total_borrowing_cost - transfer_cost -
    fx_cost. Threshold penalties and liquidity shortfall are gated by their OWN rules and
    are excluded here unless `include_penalties_in_economic_outcome` is True.
    """

    # --- economic outcome (currency units, signed; negative = loss) ---
    include_penalties_in_economic_outcome: bool = False
    warning_loss_threshold: float = -25_000.0
    escalation_loss_threshold: float = -50_000.0
    critical_loss_threshold: float = -1_000_000.0

    # --- liquidity ---
    critical_liquidity_shortfall: float = 10_000_000.0    # metrics.liquidity_shortfall above this -> CRITICAL
    warning_liquidity_buffer: float = -120_000_000.0      # metrics.minimum_cash_buffer below this -> WARNING
    escalation_liquidity_buffer: float = -250_000_000.0   # ... below this -> ESCALATE
    # minimum_cash_buffer is an INTRADAY metric (worst balance-minus-threshold at any tick
    # for any account) and is STRUCTURALLY negative in the demo scenario: acc_a_usd opens
    # at $0 against a $100M threshold, so ~-100M is unavoidable for essentially every
    # strategy. These thresholds are calibrated well below that structural floor so the
    # gate flags only a genuinely worse, strategy-driven dip -- not the scenario's own shape.

    # --- counterparty exposure (fraction of the configured CounterpartyLimit) ---
    warning_counterparty_utilization: float = 0.80
    escalation_counterparty_utilization: float = 0.95

    # --- borrowing-facility utilization (fraction of the binding cap =
    #     min(max_amount, max_intraday_draw)) ---
    warning_borrow_utilization: float = 0.90
    escalation_borrow_utilization: float = 1.00  # strict '>' -- borrowing to the ceiling is
    # permitted, so this only escalates if deliberately lowered below 1.0; otherwise a
    # maxed-out facility is a WARNING, never an ESCALATE, on its own.

    # --- rejected / no-op actions ---
    max_allowed_rejected_actions: int = 3          # ordinary no-ops above this -> ESCALATE
    max_allowed_critical_rejections: int = 0       # realism-limit rejections above this -> ESCALATE
    treat_realism_rejections_as_critical: bool = True

    # --- threshold penalties (currency units) ---
    threshold_penalty_baseline: float = 500_000.0
    threshold_penalty_warning: float = 750_000.0
    threshold_penalty_warning_multiple: float = 2.5   # OR penalties > baseline * this -> WARNING
    threshold_penalty_escalation: float = 5_000_000.0
    escalation_breach_shortfall: float = 300_000_000.0  # single-account total shortfall AND ...
    escalation_breach_ticks: int = 20                   # ... breach_tick_count over this -> ESCALATE

    # --- deferred-funds settlement-slack pressure (minutes) ---
    # slack < 0 is already an infeasibility (CRITICAL via UNFUNDED_OBLIGATION);
    # 0..escalation_deadline_pressure_minutes -> ESCALATE;
    # (escalation..warning] -> WARNING; > warning -> no deadline-pressure finding.
    escalation_deadline_pressure_minutes: int = 15
    warning_deadline_pressure_minutes: int = 45

    # --- compound ---
    max_simultaneous_warnings: int = 3  # this many distinct WARNING rules -> promote to ESCALATE


@dataclass
class FitnessResult:
    chromosome_id: str
    fitness: float
    metrics: SimulationMetrics
    feasible: bool
