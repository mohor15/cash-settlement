"""Flattens SimulationMetrics/FitnessResult into plain dicts for reporting/export."""

from dataclasses import asdict

from src.data.schemas import FitnessResult, SimulationMetrics


def metrics_to_dict(metrics: SimulationMetrics) -> dict:
    return asdict(metrics)


def fitness_result_to_dict(result: FitnessResult) -> dict:
    return {
        "chromosome_id": result.chromosome_id,
        "fitness": result.fitness,
        "feasible": result.feasible,
        **metrics_to_dict(result.metrics),
    }
