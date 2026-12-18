import copy

from src.agents.contracts import ScenarioBrief
from src.agents.scenario_liquidity_agent import build_scenario_brief
from src.data.enums import CurrencyCode
from src.data.generator import generate_scenario
from src.data.schemas import Bank, BankAccount, Currency, MarketScenario

SCENARIO = generate_scenario(2026)


def _empty_pressure_scenario() -> MarketScenario:
    """A minimal, valid, zero-obligation, zero-cash-flow scenario -- the account has a
    healthy opening balance well above its own threshold and nothing ever draws on it,
    so no projected pressure point should ever be produced."""

    return MarketScenario(
        scenario_id="empty-pressure-test",
        seed=1,
        start_time=480,
        end_time=1080,
        currencies=(Currency(CurrencyCode.USD, "US Dollar"),),
        banks=(Bank("bank_x", "Bank X"),),
        accounts=(
            BankAccount("acc_x", "bank_x", CurrencyCode.USD, opening_balance=1_000_000.0,
                        min_threshold=100_000.0, threshold_penalty_rate_bps=10.0),
        ),
        cash_flows=(),
        obligations=(),
        borrowing_facilities=(),
        lending_facilities=(),
        transfer_rules=(),
        fx_rates=(),
        cutoff_rules=(),
    )


def test_build_scenario_brief_returns_the_contract_type():
    brief = build_scenario_brief(SCENARIO)
    assert isinstance(brief, ScenarioBrief)
    assert brief.scenario_id == SCENARIO.scenario_id


def test_account_summaries_match_the_real_scenario_accounts():
    brief = build_scenario_brief(SCENARIO)
    assert len(brief.accounts_summary) == len(SCENARIO.accounts)

    by_id = {row["account_id"]: row for row in brief.accounts_summary}
    for account in SCENARIO.accounts:
        row = by_id[account.account_id]
        assert row["bank_id"] == account.bank_id
        assert row["currency"] == account.currency.value
        assert row["opening_balance"] == account.opening_balance
        assert row["threshold"] == account.min_threshold
        assert isinstance(row["currency"], str)  # plain data, not the CurrencyCode enum itself


def test_obligation_summaries_match_the_real_scenario_obligations():
    brief = build_scenario_brief(SCENARIO)
    assert len(brief.obligations_summary) == len(SCENARIO.obligations)

    by_id = {row["obligation_id"]: row for row in brief.obligations_summary}
    for obligation in SCENARIO.obligations:
        row = by_id[obligation.obligation_id]
        assert row["account_id"] == obligation.account_id
        assert row["currency"] == obligation.currency.value
        assert row["amount"] == obligation.amount
        assert row["earliest_time"] == obligation.earliest_time
        assert row["deadline"] == obligation.deadline
        assert row["hard_cutoff"] == obligation.hard_cutoff
        assert row["priority"] == obligation.priority
        assert row["flexible"] == obligation.flexible
        assert row["depends_on"] == tuple(obligation.depends_on)


def test_pressure_points_identify_the_known_acc_a_usd_shortfall():
    """acc_a_usd opens at $0 against a $100M threshold with a $300M obligation
    (earliest_time=540) due before any inflow the scenario-only projection is willing
    to count as already-arrived (strict '<' at the candidate's own tick) -- verified
    directly against the running function before being hardcoded: need_time=540,
    projected_shortfall=$400,000,000.00 exactly."""

    brief = build_scenario_brief(SCENARIO)
    by_account = {p["account_id"]: p for p in brief.projected_pressure_points}

    assert "acc_a_usd" in by_account
    point = by_account["acc_a_usd"]
    assert point["currency"] == "USD"
    assert point["at_time"] == 540
    assert point["projected_shortfall"] == 400_000_000.0


def test_pressure_points_are_deterministic_across_repeated_calls():
    first = build_scenario_brief(SCENARIO)
    second = build_scenario_brief(SCENARIO)
    assert first.projected_pressure_points == second.projected_pressure_points
    assert first.accounts_summary == second.accounts_summary
    assert first.obligations_summary == second.obligations_summary


def test_empty_scenario_produces_no_pressure_points():
    scenario = _empty_pressure_scenario()
    brief = build_scenario_brief(scenario)

    assert brief.obligations_summary == ()
    assert brief.projected_pressure_points == ()
    assert len(brief.accounts_summary) == 1
    assert brief.accounts_summary[0]["account_id"] == "acc_x"


def test_agent_does_not_mutate_the_scenario():
    scenario = generate_scenario(2026)
    before = copy.deepcopy(scenario)
    accounts_identity = scenario.accounts
    obligations_identity = scenario.obligations

    build_scenario_brief(scenario)

    assert scenario == before
    assert scenario.accounts is accounts_identity  # same tuple object, never reassigned
    assert scenario.obligations is obligations_identity


def test_agent_does_not_depend_on_run_ga():
    """Structural check: build_scenario_brief takes only a scenario (no GAConfig, no
    Chromosome, no GAResult) and the module never imports the GA engine at all."""

    import inspect

    import src.agents.scenario_liquidity_agent as module

    sig = inspect.signature(module.build_scenario_brief)
    assert list(sig.parameters.keys()) == ["scenario"]
    assert "run_ga" not in dir(module)
    assert "ga_engine" not in module.__dict__

    brief = build_scenario_brief(SCENARIO)  # succeeds with no config/GA involvement at all
    assert isinstance(brief, ScenarioBrief)


def test_scenario_brief_output_holds_only_plain_data():
    brief = build_scenario_brief(SCENARIO)
    assert isinstance(brief.accounts_summary, tuple)
    assert all(isinstance(row, dict) for row in brief.accounts_summary)
    assert isinstance(brief.obligations_summary, tuple)
    assert all(isinstance(row, dict) for row in brief.obligations_summary)
    assert isinstance(brief.projected_pressure_points, tuple)
    assert all(isinstance(row, dict) for row in brief.projected_pressure_points)
