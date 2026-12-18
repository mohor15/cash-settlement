from src.data.enums import CurrencyCode
from src.data.generator import generate_scenario
from src.data.scenario import get_account, get_cutoff


def test_scenario_generation_is_deterministic():
    s1 = generate_scenario(2026)
    s2 = generate_scenario(2026)
    assert s1 == s2


def test_scenario_generation_varies_by_seed():
    s1 = generate_scenario(2026)
    s2 = generate_scenario(777)
    assert s1 != s2


def test_scenario_has_minimum_demo_shape():
    s = generate_scenario(2026)
    assert len(s.banks) >= 3
    assert len({c.code for c in s.currencies}) >= 3
    assert len(s.obligations) >= 3
    assert any(cf.amount > 0 for cf in s.cash_flows)
    assert any(cf.amount < 0 for cf in s.cash_flows)


def test_lookup_helpers():
    s = generate_scenario(2026)
    account = get_account(s, "acc_a_usd")
    assert account.currency == CurrencyCode.USD
    assert get_cutoff(s, CurrencyCode.INR) == 960
