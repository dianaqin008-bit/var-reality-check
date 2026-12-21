"""One-day Value-at-Risk, two ways, on a rolling window.

Value-at-Risk (VaR) at 99% is the loss that should be exceeded on only 1% of
days. In this module:

  - returns are decimals (-0.02 is a 2% loss)
  - VaR is a POSITIVE number (0.02 means "a 2% loss")
  - a breach is a day whose loss is bigger than the VaR set for that day
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import norm

WINDOW = 250  # trading days, about one year. Basel's minimum look-back period.


def historical_var(returns, confidence: float = 0.99) -> float:
    """Historical-simulation VaR: read the loss straight off past returns.

    Sort the window's returns and take the (1 - confidence) quantile. No
    distribution is assumed: tomorrow is drawn from the days in the window.

    With 250 days at 99%, the 1% point falls between the 3rd and 4th worst
    days. numpy interpolates between them (position 0.01 * 249 = 2.49, counting
    the worst day as position 0).
    """
    return float(-np.quantile(returns, 1 - confidence))


def parametric_var(returns, confidence: float = 0.99) -> float:
    """Parametric (normal) VaR: assume returns follow a bell curve.

    Estimate the mean and standard deviation from the window, then take the
    (1 - confidence) quantile of a normal distribution with those values:

        VaR = -(mean + z * std),   z = -2.326 at 99%, -1.645 at 95%

    This is fast and smooth, but real returns have fatter tails than a normal
    distribution, which is exactly what the backtest is checking.
    """
    mean = np.mean(returns)
    std = np.std(returns, ddof=1)  # ddof=1: sample standard deviation
    z = norm.ppf(1 - confidence)
    return float(-(mean + z * std))


# Name shown in tables and charts -> function that computes VaR from one window
METHODS: dict[str, Callable] = {
    "Historical simulation": historical_var,
    "Parametric (normal)": parametric_var,
}


def rolling_var(
    returns: pd.Series,
    method: Callable,
    confidence: float = 0.99,
    window: int = WINDOW,
) -> pd.Series:
    """VaR for each day, using only the `window` returns BEFORE that day.

    `rolling(window)` on day t covers days t-window+1 .. t, which includes
    day t itself. A risk manager sets the VaR for day t the evening before,
    without knowing day t's return. `shift(1)` moves each estimate forward one
    day so the VaR for day t is built from days t-window .. t-1 only.

    The first `window` days have no VaR (NaN).
    """
    estimate = returns.rolling(window).apply(lambda w: method(w, confidence), raw=True)
    return estimate.shift(1)


def find_breaches(returns: pd.Series, var: pd.Series) -> pd.Series:
    """True on each day whose loss was bigger than that day's VaR.

    Days without a VaR (the first window) are left out, so the length of the
    result is the number of days actually tested.
    """
    var = var.dropna()
    return (returns.loc[var.index] < -var).rename("breach")


# TODO(you): stretch goal 1, Expected Shortfall (ES).
#   VaR says how often losses pass a line, not how bad they are once they do.
#   ES at 97.5% (the Basel "FRTB" measure) is the average loss on the worst
#   2.5% of days in the window. Write historical_es(returns, confidence) and
#   parametric_es(returns, confidence), reuse rolling_var() to roll them, and
#   compare the average loss on breach days with the ES forecast.
#
# TODO(you): stretch goal 2, volatility that reacts faster.
#   Both methods above weight all 250 days equally, so they are slow to notice
#   that markets have turned. Two fixes to try:
#     - EWMA volatility (RiskMetrics): variance_t = 0.94 * variance_(t-1)
#       + 0.06 * return_(t-1)^2, then VaR = 2.326 * sqrt(variance_t).
#       pandas: returns.pow(2).ewm(alpha=0.06, adjust=False).mean().shift(1)
#     - Volatility-weighted historical simulation (Hull and White, 1998):
#       divide each past return by the EWMA volatility of its own day, multiply
#       by today's volatility, then take the quantile.
#   Check whether either one cuts the 2020 breaches without overshooting later.
