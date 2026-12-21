import pandas as pd
import pytest

from var_reality_check.portfolio import WEIGHTS, daily_returns, portfolio_returns

DATES = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
# SYNTHETIC prices for testing only.
PRICES = pd.DataFrame({"AAA": [100.0, 110.0, 99.0], "BBB": [50.0, 49.0, 49.0]}, index=DATES)


def test_daily_returns_drop_the_first_day():
    returns = daily_returns(PRICES)
    assert list(returns.index) == list(DATES[1:])
    assert returns["AAA"].tolist() == pytest.approx([0.10, -0.10])
    assert returns["BBB"].tolist() == pytest.approx([-0.02, 0.0])


def test_portfolio_return_is_the_weighted_average():
    # Day 1: 0.6 * 10% + 0.4 * -2% = 5.2%.  Day 2: 0.6 * -10% + 0.4 * 0% = -6%.
    returns = portfolio_returns(PRICES, {"AAA": 0.6, "BBB": 0.4})
    assert returns.tolist() == pytest.approx([0.052, -0.06])


def test_default_weights_add_up_to_one():
    assert sum(WEIGHTS.values()) == pytest.approx(1.0)


def test_bad_weights_raise():
    with pytest.raises(ValueError):
        portfolio_returns(PRICES, {"AAA": 0.6, "BBB": 0.6})
    with pytest.raises(ValueError):
        portfolio_returns(PRICES, {"AAA": 0.5, "CCC": 0.5})
