import numpy as np
import pandas as pd
import pytest

from var_reality_check.var import (
    METHODS,
    find_breaches,
    historical_var,
    parametric_var,
    rolling_var,
)


def synthetic_returns(days: int = 400) -> pd.Series:
    """SYNTHETIC returns for testing only: random numbers, not market data."""
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2020-01-01", periods=days)
    return pd.Series(rng.normal(0, 0.01, days), index=dates)


def test_historical_var_is_the_second_worst_of_101_days():
    # With 101 returns the 1% point sits exactly on the 2nd worst day
    # (position 0.01 * 100 = 1, counting the worst day as position 0).
    returns = [-0.05, -0.04] + [0.001] * 99
    assert historical_var(returns, 0.99) == pytest.approx(0.04)


def test_historical_var_interpolates_on_a_250_day_window():
    # Position 0.01 * 249 = 2.49: 49% of the way from the 3rd worst (-3%)
    # to the 4th worst (-2%), so -3% + 0.49 * 1% = -2.51%.
    returns = [-0.05, -0.04, -0.03, -0.02] + [0.001] * 246
    assert historical_var(returns, 0.99) == pytest.approx(0.0251)


def test_historical_var_at_95_is_smaller_than_at_99():
    returns = synthetic_returns()
    assert 0 < historical_var(returns, 0.95) < historical_var(returns, 0.99)


def test_parametric_var_matches_hand_calculation():
    # Mean 0, sample std = sqrt((0.02^2 + 0 + 0.02^2) / 2) = 0.02.
    # 99%: 2.326348 * 0.02 = 0.046527.  95%: 1.644854 * 0.02 = 0.032897.
    returns = [-0.02, 0.0, 0.02]
    assert parametric_var(returns, 0.99) == pytest.approx(0.046527, abs=1e-6)
    assert parametric_var(returns, 0.95) == pytest.approx(0.032897, abs=1e-6)


def test_parametric_var_subtracts_the_mean():
    # Same spread as above, shifted up by 1%: the VaR falls by 1%.
    returns = [-0.01, 0.01, 0.03]
    assert parametric_var(returns, 0.99) == pytest.approx(0.046527 - 0.01, abs=1e-6)


@pytest.mark.parametrize("method", METHODS.values())
def test_rolling_var_uses_exactly_the_previous_window(method):
    returns = synthetic_returns()
    var = rolling_var(returns, method, confidence=0.99, window=250)

    # No VaR until 250 returns exist BEFORE the day.
    assert var.iloc[:250].isna().all()
    assert var.iloc[250:].notna().all()

    # The VaR for day 250 is built from days 0..249, and so on.
    assert var.iloc[250] == pytest.approx(method(returns.iloc[0:250], 0.99))
    assert var.iloc[399] == pytest.approx(method(returns.iloc[149:399], 0.99))


@pytest.mark.parametrize("method", METHODS.values())
def test_rolling_var_has_no_look_ahead(method):
    returns = synthetic_returns()
    crash_day = 300

    shocked = returns.copy()
    shocked.iloc[crash_day] = -0.50  # a crash nobody could have seen coming

    before = rolling_var(returns, method, window=250)
    after = rolling_var(shocked, method, window=250)

    # The VaR for the crash day itself, and every earlier day, must not move.
    pd.testing.assert_series_equal(before.iloc[: crash_day + 1], after.iloc[: crash_day + 1])
    # From the next day on, the crash is in the window and the VaR rises.
    assert after.iloc[crash_day + 1] > before.iloc[crash_day + 1]


def test_find_breaches_flags_losses_bigger_than_var():
    dates = pd.bdate_range("2024-01-01", periods=5)
    returns = pd.Series([-0.01, -0.03, 0.02, -0.02, -0.05], index=dates)
    var = pd.Series([np.nan, 0.02, 0.02, 0.02, 0.04], index=dates)

    flags = find_breaches(returns, var)

    assert len(flags) == 4  # the day without a VaR is not tested
    # -3% beats a 2% VaR; -2% only equals it, which is not a breach; -5% beats 4%.
    assert list(flags) == [True, False, False, True]
