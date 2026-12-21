import math

import pandas as pd
import pytest
from scipy.stats import binom

from var_reality_check.backtest import (
    backtest_by_year,
    backtest_summary,
    basel_zone,
    kupiec_pof,
)


def test_kupiec_matches_hand_calculation():
    # 5 breaches in 250 days against a 99% VaR (p = 0.01, observed rate 0.02).
    #   logL(0.01) = 5 * ln(0.01) + 245 * ln(0.99) = -23.025851 - 2.462332 = -25.488183
    #   logL(0.02) = 5 * ln(0.02) + 245 * ln(0.98) = -19.560115 - 4.949663 = -24.509778
    #   LR = -2 * (-25.488183 + 24.509778) = 1.956810
    statistic, p_value = kupiec_pof(5, 250, 0.99)
    assert statistic == pytest.approx(1.956810, abs=1e-5)
    # Chi-squared with 1 degree of freedom: P(X > LR) = erfc(sqrt(LR / 2)).
    assert p_value == pytest.approx(math.erfc(math.sqrt(1.956810 / 2)), abs=1e-6)
    assert p_value == pytest.approx(0.1619, abs=1e-4)


# Non-rejection regions at the 5% level from Kupiec (1995), as tabulated in
# Jorion, "Value at Risk" (3rd edition, chapter 6). For example at 99% over
# 510 days the model is NOT rejected when 1 < breaches < 11.
PUBLISHED_REGIONS = [
    # (confidence, days, fewest breaches not rejected, most breaches not rejected)
    (0.99, 255, 1, 6),  # published as "N < 7"; zero breaches is in fact rejected
    (0.99, 510, 2, 10),
    (0.99, 1000, 5, 16),
    (0.95, 255, 7, 20),
    (0.95, 510, 17, 35),
    (0.95, 1000, 38, 64),
]


@pytest.mark.parametrize("confidence, days, low, high", PUBLISHED_REGIONS)
def test_kupiec_reproduces_published_non_rejection_regions(confidence, days, low, high):
    not_rejected = [
        breaches
        for breaches in range(0, 120)
        if kupiec_pof(breaches, days, confidence)[1] >= 0.05
    ]
    assert not_rejected == list(range(low, high + 1))


def test_kupiec_is_zero_when_the_breach_rate_is_exactly_right():
    statistic, p_value = kupiec_pof(10, 1000, 0.99)
    assert statistic == pytest.approx(0, abs=1e-9)
    assert p_value == pytest.approx(1.0)


def test_kupiec_with_zero_breaches_is_finite():
    # With no breaches the formula collapses to -2 * T * ln(1 - p).
    statistic, p_value = kupiec_pof(0, 250, 0.99)
    assert statistic == pytest.approx(-2 * 250 * math.log(0.99))
    assert 0 < p_value < 0.05  # too FEW breaches is also a rejection


def test_basel_zone_boundaries():
    assert [basel_zone(n) for n in (0, 4)] == ["green", "green"]
    assert [basel_zone(n) for n in (5, 9)] == ["yellow", "yellow"]
    assert [basel_zone(n) for n in (10, 25)] == ["red", "red"]


def test_basel_boundaries_come_from_the_binomial_distribution():
    # Basel's rule: with a correct 99% model, the chance of seeing this many
    # breaches or fewer in 250 days is below 95% in green and at least 99.99%
    # in red.
    def chance_of_at_most(breaches):
        return binom.cdf(breaches, 250, 0.01)

    assert chance_of_at_most(4) < 0.95 <= chance_of_at_most(5)
    assert chance_of_at_most(9) < 0.9999 <= chance_of_at_most(10)


def test_backtest_summary_counts_and_expected():
    flags = pd.Series([True] * 3 + [False] * 497)
    summary = backtest_summary(flags, 0.99)
    assert summary["days"] == 500
    assert summary["breaches"] == 3
    assert summary["expected"] == pytest.approx(5.0)
    assert summary["breach_rate"] == pytest.approx(0.006)


def test_backtest_by_year_counts_each_year_and_assigns_zones():
    # SYNTHETIC breach flags for testing only.
    dates = pd.bdate_range("2021-01-01", "2023-01-31")
    flags = pd.Series(False, index=dates)
    flags.loc[["2021-03-01", "2021-03-02"]] = True  # 2 in 2021: green
    flags.loc[pd.bdate_range("2022-06-01", periods=6)] = True  # 6 in 2022: yellow

    table = backtest_by_year(flags, 0.99)

    assert list(table.index) == [2021, 2022, 2023]
    assert list(table["breaches"]) == [2, 6, 0]
    assert table.loc[2021, "days"] == 261
    assert table.loc[2021, "expected"] == pytest.approx(2.61)
    assert list(table["basel_zone"]) == ["green", "yellow", "partial year"]


def test_backtest_by_year_has_no_basel_zone_at_95():
    dates = pd.bdate_range("2021-01-01", "2021-12-31")
    table = backtest_by_year(pd.Series(False, index=dates), 0.95)
    assert "basel_zone" not in table.columns


@pytest.mark.parametrize(
    "call",
    [
        lambda: kupiec_pof(5, 0),
        lambda: kupiec_pof(-1, 250),
        lambda: kupiec_pof(251, 250),
        lambda: basel_zone(-1),
    ],
)
def test_invalid_inputs_raise(call):
    with pytest.raises(ValueError):
        call()
