"""Agent/orchestration layer (Phase 1: Optimization Agent + Validation & Risk Agent).

Every agent module here reuses existing, unmodified src/optimization and src/simulation
and src/analytics functions -- no optimizer, simulator, fitness, or GA logic is defined
or duplicated in this package. Agents exchange only the plain-data contracts in
contracts.py; none of them hold a live MarketScenario/Chromosome/GAConfig reference.
"""
