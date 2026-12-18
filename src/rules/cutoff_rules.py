"""Pure currency-cutoff predicate. No state, no side effects -- consumed by every
simulation manager that needs to check whether an operation is still allowed in a given
currency at a given time."""

from src.data.enums import CurrencyCode
from src.data.schemas import MarketScenario
from src.data.scenario import get_cutoff


def is_before_cutoff(scenario: MarketScenario, currency: CurrencyCode, time: int) -> bool:
    return time <= get_cutoff(scenario, currency)
