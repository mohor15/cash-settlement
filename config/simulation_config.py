"""Top-level configuration constants for a demo experiment run.

These are plain values consumed by scripts/run_experiment.py; they are NOT part of the
frozen MarketScenario itself (that is produced by src/data/generator.py), but they
parameterize how the scenario is generated and how the GA is configured.
"""

from src.data.schemas import GAConfig, RealismConfig, RiskGateConfig

SCENARIO_SEED = 2026

# Optional "industrial realism" constraints (see src/data/schemas.py::RealismConfig).
# Every flag defaults to False -> generate_scenario(SCENARIO_SEED, realism=REALISM_CONFIG)
# then returns the byte-identical pre-realism demo scenario. Flip any flag to True to
# activate that constraint end-to-end (decoder window bounds, simulator enforcement,
# validator detection); fitness/GA mechanics are unchanged either way.
REALISM_CONFIG = RealismConfig(
    enable_processing_delays=False,
    enable_payment_rail_cutoffs=False,
    enable_borrow_draw_limits=False,
    enable_counterparty_limits=False,
    enable_fx_notional_limits=False,
)

DAY_START_MINUTES = 8 * 60  # 08:00
DAY_END_MINUTES = 18 * 60  # 18:00

DEFAULT_GA_CONFIG = GAConfig(
    population_size=60,
    generations=80,
    elite_count=4,
    tournament_size=3,
    mutation_rate=0.15,
    crossover_rate=0.8,
    random_seed=42,
    parallel_evaluation=True,
    max_workers=None,
    max_discretionary_actions=12,
    time_grid_step=15,
    hard_violation_penalty=1_000_000.0,
)

RANDOM_BASELINE_SEED = 777
RANDOM_BASELINE_COUNT = 5

# Deterministic Escalation / Human-in-the-Loop gate policy (see
# src/data/schemas.py::RiskGateConfig and src/agents/escalation_gate.py). This is the
# canonical place to tune escalation thresholds; run_pipeline() uses an identical
# RiskGateConfig() by default. Changing values here changes only which strategies are
# routed to human review -- it never touches the GA, simulator, fitness, or the Qwen
# explanation workflow.
RISK_GATE_CONFIG = RiskGateConfig()
