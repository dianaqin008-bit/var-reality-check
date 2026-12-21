"""Backtesting: did the VaR model get breached as often as it promised?

A 99% VaR should be breached on about 1% of days: 2.5 times in 250 days.
Far more breaches means the model understates risk. Far fewer means it
overstates risk, which ties up capital for no reason.
"""

from __future__ import annotations

import pandas as pd
from scipy.special import xlogy
from scipy.stats import chi2

# Basel Committee (1996), "Supervisory framework for the use of backtesting",
# Table 2: zones for a 99% one-day VaR tested over 250 trading days.
GREEN_MAX = 4  # 0 to 4 breaches: green, the model is accepted
YELLOW_MAX = 9  # 5 to 9: yellow, capital multiplier rises. 10 or more: red.

# A calendar year has 250 to 253 trading days. A shorter sample is not
# comparable with the 250-day Basel table, so it gets no zone.
MIN_DAYS_FOR_ZONE = 240


def _log_likelihood(breaches: int, days: int, breach_probability: float) -> float:
    """Log of p^x * (1 - p)^(T - x): how likely this breach count is if the
    true breach probability is p. (xlogy treats 0 * log(0) as 0.)"""
    return float(
        xlogy(breaches, breach_probability)
        + xlogy(days - breaches, 1 - breach_probability)
    )


def kupiec_pof(breaches: int, days: int, confidence: float = 0.99) -> tuple[float, float]:
    """Kupiec (1995) proportion-of-failures test. Returns (statistic, p-value).

    Null hypothesis: the true breach probability is p = 1 - confidence.
    The test compares how likely the observed count is under p with how likely
    it is under the observed breach rate x / T:

        LR = -2 * [ logL(p) - logL(x / T) ]

    If the model is right, LR follows a chi-squared distribution with one
    degree of freedom. A p-value below 0.05 (LR above 3.84) rejects the model.

    The test is two-sided: it also rejects a model with too FEW breaches.
    """
    if days <= 0 or not 0 <= breaches <= days:
        raise ValueError("need days > 0 and 0 <= breaches <= days")

    expected_rate = 1 - confidence
    observed_rate = breaches / days
    statistic = -2 * (
        _log_likelihood(breaches, days, expected_rate)
        - _log_likelihood(breaches, days, observed_rate)
    )
    p_value = float(chi2.sf(statistic, df=1))
    return statistic, p_value


def basel_zone(breaches: int) -> str:
    """Basel traffic-light zone for a 99% VaR over about 250 trading days."""
    if breaches < 0:
        raise ValueError("breaches cannot be negative")
    if breaches <= GREEN_MAX:
        return "green"
    if breaches <= YELLOW_MAX:
        return "yellow"
    return "red"


def backtest_summary(breach_flags: pd.Series, confidence: float = 0.99) -> dict:
    """Breach count against the expected count for one set of days."""
    days = len(breach_flags)
    breaches = int(breach_flags.sum())
    statistic, p_value = kupiec_pof(breaches, days, confidence)
    return {
        "days": days,
        "breaches": breaches,
        "expected": days * (1 - confidence),
        "breach_rate": breaches / days,
        "kupiec_stat": statistic,
        "kupiec_p": p_value,
    }


def backtest_by_year(breach_flags: pd.Series, confidence: float = 0.99) -> pd.DataFrame:
    """One row per calendar year: breaches, expected breaches, Kupiec p-value.

    For a 99% VaR the Basel zone is added. The Basel table is only defined at
    99%, so other confidence levels get no zone column.

    One year is a small sample (about 250 days, 2.5 expected breaches), so the
    yearly Kupiec test is weak: it can only reject a model that failed badly.
    """
    rows = []
    for year, flags in breach_flags.groupby(breach_flags.index.year):
        row = {"year": int(year), **backtest_summary(flags, confidence)}
        if abs(confidence - 0.99) < 1e-9:
            enough_days = row["days"] >= MIN_DAYS_FOR_ZONE
            row["basel_zone"] = basel_zone(row["breaches"]) if enough_days else "partial year"
        rows.append(row)
    return pd.DataFrame(rows).set_index("year")
