"""The portfolio being tested, and its daily returns.

Returns are decimals everywhere in this project (-0.02 is a 2% loss).
"""

from __future__ import annotations

import pandas as pd

# ASSUMPTION: a simple all-ETF portfolio a Canadian student might hold.
# Every ETF here started trading before 2013, so the test covers the 2020 crash.
# (XEQT.TO only began in August 2019, too late for a 250-day window before March 2020.)
WEIGHTS = {
    "VFV.TO": 0.40,  # Vanguard S&P 500 Index ETF (US stocks, in Canadian dollars)
    "XIU.TO": 0.30,  # iShares S&P/TSX 60 Index ETF (large Canadian stocks)
    "ZEB.TO": 0.20,  # BMO Equal Weight Banks Index ETF (the big six banks)
    "ZAG.TO": 0.10,  # BMO Aggregate Bond Index ETF (Canadian bonds)
}


def daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Simple daily return of each column: today's price / yesterday's price - 1.

    The first day has no "yesterday", so it is dropped.
    """
    return prices.pct_change().dropna(how="all")


def portfolio_returns(prices: pd.DataFrame, weights: dict[str, float] = WEIGHTS) -> pd.Series:
    """Daily return of a portfolio held at fixed weights.

    The portfolio return is the weighted average of the ETF returns. Using the
    same weights every day assumes the portfolio is rebalanced back to its
    targets at each close. A buy-and-hold portfolio would drift toward whatever
    rose most.
    """
    if abs(sum(weights.values()) - 1.0) > 1e-9:
        raise ValueError("weights must add up to 1")
    missing = [ticker for ticker in weights if ticker not in prices.columns]
    if missing:
        raise ValueError(f"no prices for {missing}")

    returns = daily_returns(prices[list(weights)])
    weighted = returns * pd.Series(weights)
    return weighted.sum(axis=1).rename("portfolio")
