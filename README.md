# Cash Settlement Optimizer AI

Intraday, multi-bank, multi-currency **cash / liquidity management optimization**.

Given a frozen scenario of cash inflows/outflows, settlement obligations, bank
thresholds, borrowing/lending facilities, transfer costs, FX rates, and currency
cutoffs, a Genetic Algorithm searches for the cash-management plan (when to borrow,
repay, lend, transfer, convert FX, and settle each obligation) that minimizes economic
cost / maximizes liquidity efficiency, subject to hard constraints (currency cutoffs,
non-negotiable obligation deadlines, facility capacity).

This is **not** predictive ML, settlement-failure prediction, or generic portfolio
optimization -- see `IMPLEMENTATION_PLAN.md` for the full architecture rationale.

## Quick start

```bash
pip install -r requirements.txt

python scripts/run_agent_pipeline.py  # <-- the demo: full explainable pipeline for demo-2026
python scripts/run_experiment.py      # GA run + random baseline + comparison + results/
python scripts/run_comparison.py      # GA vs a larger batch of random trials

pytest --ignore=tests/test_ollama_integration.py     # 242 deterministic tests
pytest tests/test_ollama_integration.py -s           # 1 real local-Ollama test (self-skips if unavailable)
```

`scripts/run_agent_pipeline.py` and `scripts/run_experiment.py` must be run as real
scripts (not `python -c ...`): parallel GA evaluation uses `ProcessPoolExecutor` with
Windows' `spawn` start method, which re-imports the entry-point module in each worker.

`scripts/run_agent_pipeline.py` is the one command for the end-to-end demo. It runs the
frozen `demo-2026` scenario through the four-agent pipeline, prints a 12-section
plain-language story of what the winning strategy did, and writes
`results/agent_pipeline_result.json`. The story's sections 1-10 are 100% deterministic
and authoritative; section 11 (the local Qwen summary) is gated by `verify_claims` and
may or may not verify on any given run (see **Trust boundary** below) -- either way the
deterministic sections stand on their own.

## Architecture

```
Scenario generator (seeded, run once) -> frozen MarketScenario
        |
GA population of Chromosomes (candidate CashManagementPlans)
        |
        +--> [worker] Chromosome + frozen Scenario --> IntradaySimulator --> SimulationResult
        |                                                                        |
        |                                                                 SimulationMetrics
        |                                                                        |
        +---------------------------------------------------------------- FitnessEngine --> FitnessResult
        |
Selection (tournament) + Elitism + Crossover + Mutation + Repair --> next generation
        |
Best Chromosome after N generations -> Reporting (timeline, balances, event log, GA vs random)
```

The simulator (`src/simulation/`) contains no GA or scoring logic -- it only executes
cash mechanics and records what happened. The fitness engine (`src/optimization/
fitness.py`) is the single place `SimulationMetrics` become a score. The GA
(`src/optimization/ga_engine.py`) never touches cash balances directly.

### Chromosome representation

Fixed-length, documented in `src/optimization/chromosome.py`:

- **obligation_genes**: one `ObligationDecision(execute_time)` per settlement obligation
  (same order as the scenario). Non-flexible obligations are pinned to `earliest_time`
  by `repair()`.
- **action_genes**: a fixed-length list (`GAConfig.max_discretionary_actions`) of
  `ActionGene` slots, each either disabled or encoding one BORROW / REPAY / LEND /
  WITHDRAW_LENDING / TRANSFER / FX_CONVERT action against `(our_account_id,
  counterparty_id)` plus a time slot and an amount fraction.

Fixed length keeps crossover/mutation simple: any gene position in any chromosome can be
perturbed or swapped independently without changing the chromosome's shape, and every
gene is copied *whole* during crossover so an account and its counterparty can never be
mismatched by a partial-gene combination.

### Fitness formula

```
fitness = benefit - cost - hard_violation_penalty * hard_constraint_violations

cost    = 1.0*borrowing_cost + 1.0*threshold_penalties + 1.0*transfer_cost + 1.0*fx_cost
          + 0.5*liquidity_shortfall + 0.02*idle_cash + 1000.0*no_op_actions
benefit = 1.0*lending_income + 500000.0*cash_utilization
```

Centralized in `src/optimization/fitness.py` (weights are the constants there). Fitness
is an internal **ranking score, not money** -- for `demo-2026` it is negative
(`-196,399.30`) because the weighted cost terms outweigh the weighted benefit terms; it
is still the best score the GA found. A chromosome with any unfunded obligation (a
hard-cutoff violation) is `feasible=False` and receives a very large penalty, but still
gets a finite score so the GA can rank "less bad" infeasible chromosomes.

### Parallelization

`src/optimization/parallel_evaluator.py::evaluate_population` is the only place the GA
scores a generation. It either loops sequentially or fans each chromosome out to its own
`ProcessPoolExecutor` worker, controlled by `GAConfig.parallel_evaluation` /
`max_workers`. Every worker call is self-contained: it receives the frozen scenario, one
chromosome, and the config, and builds its own simulator from scratch inside
`evaluate_chromosome`. Nothing mutable is shared between workers or with the
coordinator; results are index-aligned regardless of completion order. `tests/
test_parallel.py` asserts sequential and parallel evaluation produce identical fitness
for the same population.

### Scenario freezing

`src/data/generator.py::generate_scenario(seed)` is called exactly once per experiment
(`scripts/run_experiment.py`). The same frozen `MarketScenario` instance is used for
every chromosome evaluation and for the random baseline -- nothing regenerates it
mid-run.

### Random baseline

`src/optimization/population.py::generate_random_feasible_plan` builds one random
candidate through the same chromosome/repair path as GA initialization, with no GA
machinery involved, then scores it through the exact same `evaluate_population` /
fitness pipeline as GA candidates -- proving any GA advantage comes from optimization,
not from a different evaluation path.

## Demo scenario

`src/data/generator.py` builds a fixed 5-bank, 4-currency scenario (USD/GBP/INR/EUR)
that reproduces the business example from the design brief: Bank A's USD account starts
empty, receives $200M at 09:00, owes $300M around 09:50 (hard cutoff), and receives
further inflows at 14:00/15:00 -- a genuine intraday liquidity shortage followed by an
excess-cash window. INR carries a hard 16:00 cutoff obligation. A handful of secondary
flows are jittered by a seed-local `random.Random(seed)` (never the global `random`
module) for texture across seeds while keeping this core story intact.

## Optional realism constraints

Five industrial settlement/market constraints can be switched on **without changing the
architecture, the GA, the fitness function, or the demo scenario**. They are governed by
`RealismConfig` (`src/data/schemas.py`); every flag defaults to `False`, and
`generate_scenario(seed)` with no `realism=` argument is byte-for-byte the pre-realism
scenario. Flip a flag in `config/simulation_config.py::REALISM_CONFIG` to activate one
end-to-end.

| # | Flag | Effect | New field(s) |
|---|------|--------|--------------|
| 1 | `enable_processing_delays` | A `BORROW` draw-down / `FX_CONVERT` credits the destination only after a delay; funds are unusable until then (new within-tick **step 0** in `simulator.py` drains matured `CashState.pending_credits`). | `BorrowingFacility.processing_delay_minutes`, `FXRate.settlement_delay_minutes` |
| 2 | `enable_payment_rail_cutoffs` | An obligation must be **released** at/before its rail cutoff or it goes `UNFUNDED_AT_CUTOFF` (reuses the existing sticky hard-constraint path; `repair()` bounds the GA release window to it). | `SettlementObligation.rail_cutoff` |
| 3 | `enable_borrow_draw_limits` | Cap on cumulative principal drawn from one facility across the day (`CashState.borrow_drawn_today`). `min_amount` already acts as the minimum single-draw size. | `BorrowingFacility.max_intraday_draw` |
| 4 | `enable_counterparty_limits` | Aggregate `(borrow-from + lend-to)` exposure per bank is capped; an over-limit `BORROW`/`LEND` is rejected as a soft no-op (like facility-capacity over-draw). `src/rules/counterparty_rules.py`. | `MarketScenario.counterparty_limits` (`CounterpartyLimit`) |
| 5 | `enable_fx_notional_limits` | Per-route ceiling on the source amount of a single `FX_CONVERT`. | `FXRate.max_notional` |

Deterministic within-tick order (constraint 1 adds step 0; steps 1-5 are unchanged):
**0 matured deferred credits → 1 exogenous cash flows → 2 discretionary actions
(`_ACTION_ORDER`) → 3 obligation settlements → 4 threshold checks → 5 balance snapshot.**

The simulator remains the source of truth: it enforces every constraint, and fitness
prices the consequences through its **existing** terms (`unfunded_obligations`,
`number_of_rejected_actions`, `threshold_penalties`, `liquidity_shortfall`) — no fitness
weight or `SimulationMetrics` field was added. The Validation & Risk agent independently
re-simulates and surfaces the new categories on `ValidationReport`
(`rail_cutoff_violations`, `counterparty_exposure_flagged`, `deferred_credits`,
`realism_notional_rejections`) via `src/analytics/realism_diagnostics.py`.

`python scripts/export_scenario.py --realism` writes `scenario_2026_realism.json` showing
every new field populated.

## Known simplifications

- **Rates are flat, not annualized.** Borrowing/lending bps are applied once against the
  notional (`amount * rate_bps / 10000`), matching the "borrow at 2 bps" framing in the
  brief, since this models a single trading day.
- **Financing P&L vs. cash mechanics.** Borrow/lend principal moves cash immediately;
  the bps cost/income is recorded as an economic metric on the ledger event, not netted
  into the same-day cash balance (real financing costs typically settle later). Transfer
  and FX fees, by contrast, *are* deducted from cash immediately, since they are real
  settlement-fee debits.
- **Cross-currency summation in a few reporting metrics** (`idle_cash`,
  `final_cash_position`) sums raw amounts across accounts that may be in different
  currencies. These are secondary/reporting metrics, not primary fitness drivers, and
  this is acceptable for a single-desk prototype -- a production system would convert to
  a base currency first.
- **The process pool is recreated every generation** in `parallel_evaluator.py`, trading
  some overhead for a simple, obviously-correct sequential/parallel switch.

## Explainable agent pipeline (the demo)

`scripts/run_agent_pipeline.py` wraps the frozen `demo-2026` scenario in a four-agent
pipeline whose whole purpose is to explain **what** the GA selected and **what happened
when it ran** -- without ever letting a language model make or change a decision.

```
data/scenario (frozen, seeded)
        |
   Scenario & Liquidity Agent  -> ScenarioBrief (accounts, obligations, projected pressure point)
        |
   Optimization Agent          -> run_ga()  ->  winning Chromosome        [the ONLY GA call site]
        |                              |
        |                          decode()  ->  CashManagementPlan (exact borrow/lend/FX/repay
        |                              |          actions + obligation release times)
        |                       run_simulation()  ->  SimulationResult (event log, balance timeline)
        |
   Validation & Risk Agent      -> independently re-decodes + re-simulates the SAME chromosome,
        |                          recomputes every metric, compares to what the GA reported
        |                          -> ValidationReport  (feasible, breaches, no-ops,
        |                             independent_recheck_matches_ga, strategy_timeline)
        |
   typed fact table  +  compact strategy_timeline        (built from the ValidationReport)
        |
   Explanation Agent (local Qwen via Ollama)  -> summary / findings / recommendation + `claims[]`
        |
   verify_claims  ->  every quantitative claim checked against the fact table
   quarantine     ->  any sentence whose number is not fact-backed is removed, not published
   trust gate     ->  `verified` = True only if every published number is fact-backed
        |
   render_story()  ->  the 12-section plain-language report (presentation only, no arithmetic)
```

### The four agents

| Agent | Does | Never does |
|---|---|---|
| **Scenario & Liquidity** | deterministic read-only summary of the frozen scenario | run the GA, touch a chromosome |
| **Optimization** | thin adapter to `run_ga()` -- returns the winning chromosome | any optimization logic of its own; call an LLM |
| **Validation & Risk** | independent re-decode + re-simulation + recompute + cross-check | search for or change a strategy (it is *not* a second optimizer) |
| **Explanation (Qwen)** | narrate the already-computed, already-validated facts in prose | recalculate metrics, invent values/actions/evidence IDs, change the GA result, override validation |

### Trust boundary

```
GA decides            ->  authoritative: the exact CashManagementPlan
Simulator measures    ->  authoritative: balances, settlements, costs, income, penalties
Validation checks     ->  authoritative: independent re-run agrees with the GA
Qwen narrates         ->  prose only, quantitatively untrusted until checked
verify_claims checks  ->  each numeric claim must reference one registered fact whose
                          value / unit / currency / scale / meaning all agree
quarantine + trust    ->  unbacked quantitative sentences are dropped from the published
  gate                    summary; `verified` reflects whether anything was dropped
```

`verify_claims`, grounding, quarantine and the `verified` gate are never weakened to
make a Qwen response "pass". A `verified=False` demo run is the trust gate **working** --
it means `qwen3:8b` produced a claim error and the pipeline refused to publish it.

### Authoritative facts vs. interpretation vs. Qwen prose

The rendered story labels every line:

* **FACT — GA DECISION / SIMULATOR CONSEQUENCE / EXOGENOUS EVENT / OBLIGATION** — copied
  verbatim from `plan.actions` / `plan.obligation_decisions` / `sim_result.events` /
  `sim_result.balance_timeline`. No arithmetic is done in presentation code.
* **INTERPRETATION** — a plausible reading of timing/balances, explicitly *not* recorded
  GA intent (e.g. "an FX conversion occurs shortly before the USD obligation" is
  chronology; "the GA converted INR *in order to* fund that obligation" is not stated).
* **Qwen prose** (section 11) — only shown after `verify_claims`; any quantitative
  sentence it could not back is quarantined and listed under `verification_failures`.

### Known limitation (deliberate, not a defect)

> We know exactly what strategy the GA selected and what happened when it was executed.
> The optimizer does not currently record **why** each individual action was selected or
> which alternatives were rejected.

The GA is treated as a black-box search. There is no per-action rationale field, no
action→obligation causal link for borrow/lend/FX actions, no rejected-alternative
tracking, and no candidate-population explanation. This is an intentional scope boundary
(see `IMPLEMENTATION_PLAN.md` §11). Section 9 of the demo output states it explicitly.

### Reproducible example

The last successful `demo-2026` run is in `results/agent_pipeline_result.json`. The
deterministic result is stable across runs:

```
GA        : best_fitness = -196,399.30   feasible = True
Validation : feasible = True   hard_constraint_violations = 0   obligations settled 5/5
             unfunded = 0   independent_recheck_matches_ga = True   threshold breaches = 1
Winning    : 1 borrow (Bank B, 3.0 bps), 4 lend (Bank D x2 / Bank A / Bank B),
strategy     2 FX (INR->USD), 2 partial repays; one soft threshold breach on acc_a_usd
             (12:54-13:00) costing $420,054.12 in penalties -- feasible despite it.
```

`verified` on the Qwen section depends on that run's `qwen3:8b` generation and is not
reproducible; both outcomes are handled correctly.

## Project structure

```
config/simulation_config.py    Experiment-level constants (scenario seed, default GAConfig)
src/data/                       Enums, dataclasses, scenario generator, scenario lookups
src/simulation/                 Deterministic intraday simulator (state/ledger/managers/events/metrics)
src/rules/                      Pure business-rule predicates (cutoff/liquidity/borrowing/lending/transfer)
src/optimization/               Chromosome, repair, crossover, mutation, selection, fitness, GA engine, parallel evaluator
src/analytics/                  Metrics flattening, GA-vs-random comparison, reporting,
                                narrative.py (event-log prose), breach_analysis.py,
                                strategy_timeline.py (compact structured winning-strategy timeline)
src/agents/                     Four-agent pipeline:
                                  scenario_liquidity_agent.py, optimization_agent.py,
                                  validation_risk_agent.py, explanation_agent.py (Qwen),
                                  llm_client.py (local Ollama, the ONLY LLM call site),
                                  orchestrator.py, contracts.py (frozen plain-data contracts)
scripts/run_agent_pipeline.py   The demo: frozen scenario -> four agents -> 12-section story + JSON
scripts/run_experiment.py       GA + baseline + comparison + saved results
scripts/run_comparison.py       GA vs a larger batch of random trials
tests/                          pytest unit tests (242 deterministic + 1 real-Ollama, self-skipping)
results/                        JSON/CSV/Markdown output of the last run(s)
```
