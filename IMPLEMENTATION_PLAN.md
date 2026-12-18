# Implementation Plan — Cash Settlement Optimizer AI

## 1. Problem Scope

Intraday, multi-bank, multi-currency **cash / liquidity management optimization**. Given a frozen
scenario of cash inflows/outflows, settlement obligations, bank thresholds, borrowing/lending
facilities, transfer costs, FX rates, and currency cutoffs, find the cash-management plan (when to
borrow, lend, transfer, convert FX, settle) that minimizes economic cost / maximizes liquidity
efficiency, subject to hard constraints (cutoffs, unbreakable obligations, capacity limits).

This is explicitly **not** predictive ML, settlement-failure prediction, credit scoring, or generic
portfolio optimization. The optimizer is a Genetic Algorithm; the simulator evaluates consequences;
the fitness engine scores those consequences.

## 2. Architecture / Data Flow

```
Scenario generator (seeded, run once) -> frozen MarketScenario
        |
        v
GA population of Chromosomes (candidate CashManagementPlans)
        |
        +--> [worker] Chromosome + frozen Scenario --> IntradaySimulator --> SimulationResult
        |                                                                        |
        |                                                                        v
        |                                                                 SimulationMetrics
        |                                                                        |
        |                                                                        v
        +---------------------------------------------------------------- FitnessEngine --> FitnessResult
        |
        v
Selection (tournament) + Elitism + Crossover + Mutation + Repair --> next generation
        |
        v
Best Chromosome after N generations -> best CashManagementPlan
        |
        v
Reporting (timeline, balances, event log, convergence, GA vs Random baseline)
```

Strict separation: simulator never scores fitness; GA never touches cash balances directly; fitness
engine only reads `SimulationMetrics` produced by the simulator.

## 3. Data Model (src/data/schemas.py, enums.py)

`Currency`, `Bank`, `BankAccount`, `CashFlow`, `SettlementObligation`, `BorrowingFacility`,
`LendingFacility`, `TransferRule`, `FXRate`, `CutoffRule`, `MarketScenario` (frozen container),
`CashState`, `CashAction`, `CashManagementPlan`, `SimulationEvent`, `SimulationResult`,
`SimulationMetrics`, `GAConfig`, `Chromosome`, `FitnessResult`. Enums: `ActionType` (BORROW, REPAY,
LEND, WITHDRAW_LENDING, TRANSFER, FX_CONVERT, SETTLE, HOLD), `EventType`, `CurrencyCode`.

All scenario-side objects are frozen dataclasses (`frozen=True`) so a `MarketScenario` instance is
safely shared read-only across processes (each worker gets its own pickled copy anyway — process
pool arguments are copied, not shared memory — so "frozen" here is about *logical* immutability /
preventing accidental in-process mutation bugs, not an OS-level guarantee).

## 4. Chromosome Representation

**Fixed-length slot representation**, not a free variable-length action list, so crossover/mutation
stay simple and always produce structurally valid genomes:

- A chromosome has one **gene per settlement obligation** (decision: execute-as-is / delay within
  window) plus a fixed-size list of **discretionary action slots** (borrow/lend/transfer/fx genes),
  count = `GAConfig.max_discretionary_actions` (default 12).
- Each discretionary gene: `(enabled: bool, action_type, timestamp_slot, source_bank_id,
  dest_bank_id/facility_id, currency, amount_fraction)`. `amount_fraction` is relative to a
  precomputed max feasible amount at repair time, so mutation/crossover can't produce
  wildly-out-of-range amounts.
- Genes that are structurally invalid (references a non-existent bank/currency pairing, etc.) or
  that would violate a hard constraint after repair are neutralized to `HOLD`/disabled rather than
  rejecting the whole chromosome — this keeps the GA's search space closed under crossover/mutation.
- This is documented in `src/optimization/chromosome.py`.

## 5. Simulator (src/simulation/)

Event-driven, single-threaded per invocation, deterministic given (scenario, plan). Advances a
discrete clock over sorted event times (cash flow times, obligation windows, plan action
timestamps). Sub-modules: `state.py` (mutable per-simulation `CashState`, never shared),
`clock.py`, `ledger.py`, `bank_manager.py`, `borrowing_manager.py`, `lending_manager.py`,
`transfer_manager.py`, `fx_engine.py`, `dependency_graph.py` (DAG for obligation prerequisites),
`settlement_manager.py`, `events.py`, `metrics.py`. `simulator.py` orchestrates all of the above and
returns `SimulationResult` (event log + final state) and lets `metrics.py` derive
`SimulationMetrics` from that result. No global/class-level mutable state anywhere — every
simulation constructs its own state from the frozen scenario + plan.

## 6. Fitness (src/optimization/fitness.py)

Single centralized weighted-sum formula reading only `SimulationMetrics`:

```
fitness = - w1*borrowing_cost - w2*threshold_penalties - w3*transfer_cost - w4*fx_cost
          - w5*liquidity_shortfall_cost - w6*idle_cash_cost
          + w7*lending_income + w8*cash_utilization_score
          - HARD_PENALTY * (hard_constraint_violations + cutoff_violations + unfunded_obligations)
```

Weights centralized as constants in `fitness.py`. Hard violations dominate via a large fixed penalty
so any feasible chromosome outranks any infeasible one.

## 7. Parallelization (src/optimization/parallel_evaluator.py)

`evaluate_population(population, scenario, config)`:
- `config.parallel_evaluation=True` -> `ProcessPoolExecutor(max_workers=config.max_workers)`,
  submits `(scenario, chromosome, config)` per chromosome to a module-level worker function that
  builds its own simulator and returns a plain-data `FitnessResult` (picklable).
- `config.parallel_evaluation=False` -> plain sequential loop, identical worker function.
- No shared executor state between chromosomes; each worker call is fully self-contained. The
  GA engine is the only place that mutates population state, and only after all fitness results are
  back (barrier at generation boundary).
- Determinism note (documented in code): the *simulator* is deterministic given (scenario, plan);
  ordering of results is deterministic (index-aligned with input population) even though workers
  complete out of order, because we pair `(index, future)`. If a chromosome's own construction ever
  needs randomness, it is derived from `GAConfig.random_seed` combined with the chromosome's index,
  never from a shared RNG instance — that is the one documented limitation of parallel RNG use.

## 8. Scenario Freezing

`src/data/generator.py::generate_scenario(seed) -> MarketScenario` is called exactly once in
`scripts/run_experiment.py`. The same frozen instance is passed to every chromosome evaluation, the
GA, and the random baseline. Nothing regenerates it mid-run.

## 9. Random Baseline

`src/optimization/population.py` (or a small `baseline.py`) exposes
`generate_random_feasible_plan(scenario, seed) -> Chromosome`, evaluated through the exact same
`parallel_evaluator` / `fitness` pipeline as GA candidates. No GA machinery involved.

## 10. Development Phases

1. Project structure, enums, dataclasses, `GAConfig`, simulation config.
2. Scenario generator + deterministic demo scenario (3-5 banks, 3+ currencies).
3. Cash state, ledger, bank/borrowing/lending/transfer/FX managers.
4. Simulator + event system + dependency graph.
5. Metrics + fitness engine.
6. Chromosome + validation/repair.
7. GA operators (selection, crossover, mutation) + GA engine (sequential first).
8. Parallel population evaluator; verify sequential == parallel equivalence.
9. Experiment runner + random baseline.
10. Reporting (tables, timelines, convergence, event log) + README.

After each phase: import/smoke-test the new modules with a tiny script before moving on; no huge
multi-generation runs until phase 9.

## 11. Explicit Non-Goals

No ML/LLM decision-making, no microservices/DB/Kafka/Docker/K8s/REST API. Pure local Python
prototype (stdlib `concurrent.futures` + dataclasses; numpy/pandas optional for reporting only).

> A later four-agent explanation pipeline (`src/agents/`, `scripts/run_agent_pipeline.py`)
> adds a local-LLM (Qwen via Ollama) **narration** layer. It preserves this non-goal:
> the LLM never optimizes, decides, or alters any result -- it only turns
> already-computed, independently-validated facts into prose, and every quantitative
> claim it makes is checked against a typed fact table (`verify_claims`) and quarantined
> if unbacked. The GA is still treated as a black box: the system explains **what** it
> selected and **what happened**, never **why** it selected it (no per-action rationale,
> no rejected-alternative tracking).
