# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # VaR Reality Check
#
# **Did Value-at-Risk hold up on a typical Canadian student ETF portfolio?**
#
# A 99% one-day Value-at-Risk (VaR) is the loss a portfolio should exceed on
# only 1 day in 100. Banks report it every day, and a market risk team has to
# prove the number can be trusted. That check is called backtesting: count the
# days when the actual loss was bigger than the VaR (breaches) and compare the
# count with what the model promised.
#
# This notebook backtests two standard VaR methods on a four-ETF portfolio from
# 2014 to 2026 and asks:
#
# 1. How often did the daily loss exceed the 99% VaR?
# 2. What happened in 2020 and 2022?
# 3. Which method failed worst?
#
# Numbers quoted in the text come from the saved data file (prices to
# 18 December 2026). If you rebuild the data, re-read the text against the
# tables.

# %%
import sys
from pathlib import Path

import pandas as pd

# The notebook lives in notebooks/, the package one level up.
PROJECT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(PROJECT))

from var_reality_check import charts
from var_reality_check.backtest import backtest_by_year, backtest_summary
from var_reality_check.portfolio import WEIGHTS, daily_returns, portfolio_returns
from var_reality_check.prices import ensure_prices
from var_reality_check.var import METHODS, WINDOW, find_breaches, rolling_var

FIGURES = PROJECT / "figures"
FIGURES.mkdir(exist_ok=True)
pd.set_option("display.precision", 3)

# %% [markdown]
# ## 1. Data
#
# Daily dividend-adjusted closing prices from Yahoo Finance for four
# Toronto-listed ETFs. The first run downloads them and saves
# `data/processed/prices.csv` on your machine; later runs read that file.
#
# **Assumption: the portfolio.** 40% US stocks, 30% large Canadian stocks, 20%
# Canadian banks, 10% Canadian bonds, rebalanced to those weights every day.
# All four ETFs have traded since 2012 or earlier, so the test covers the 2020
# crash. XEQT.TO, the popular all-in-one fund, only started in August 2019,
# which is too late to have 250 days of history before March 2020.

# %%
prices = ensure_prices(list(WEIGHTS))

portfolio_table = pd.DataFrame(
    {
        "weight": pd.Series(WEIGHTS),
        "first_price": prices.iloc[0],
        "last_price": prices.iloc[-1],
    }
)
print(f"{len(prices):,} trading days, {prices.index[0]:%Y-%m-%d} to {prices.index[-1]:%Y-%m-%d}")
print(f"Missing prices: {int(prices.isna().sum().sum())}")
portfolio_table

# %%
returns = portfolio_returns(prices)

# Worst day, best day and volatility of each ETF and of the portfolio, in percent.
all_returns = daily_returns(prices).assign(portfolio=returns)
pd.DataFrame(
    {
        "worst_day_%": all_returns.min() * 100,
        "best_day_%": all_returns.max() * 100,
        "daily_volatility_%": all_returns.std() * 100,
    }
).round(2)

# %% [markdown]
# The table is a sanity check on the download: the worst and best days should
# be believable for each fund. The extreme days are all in March 2020.

# %% [markdown]
# ## 2. Method
#
# For every trading day, both methods look at the previous 250 daily returns
# (about one year) and estimate the loss that should be exceeded 1% of the time.
#
# - **Historical simulation** reads that loss straight off the 250 past
#   returns (the 1% quantile). It assumes nothing about the shape of returns,
#   only that the next day resembles the last year.
# - **Parametric (normal)** measures the mean and standard deviation of the
#   250 returns and assumes a bell curve: VaR = -(mean - 2.326 x std).
#
# **No look-ahead.** The VaR for day *t* uses returns up to day *t-1* only.
# `rolling_var` does this with a one-day shift, and
# `tests/test_var.py` checks it.
#
# The first VaR is available in November 2013. Counting starts on the first
# trading day of 2014 so that every year in the tables is a full year (2026
# stops at 18 December).

# %%
BACKTEST_START = "2014-01-01"

var_99 = {}
breaches_99 = {}
for method_name, method in METHODS.items():
    var = rolling_var(returns, method, confidence=0.99, window=WINDOW)
    var_99[method_name] = var.loc[BACKTEST_START:]
    breaches_99[method_name] = find_breaches(returns, var_99[method_name])

tested_returns = returns.loc[BACKTEST_START:]
print(f"Days tested: {len(tested_returns):,}")
(pd.DataFrame(var_99) * 100).describe().loc[["mean", "min", "max"]].round(2)

# %% [markdown]
# The table above is the 99% VaR in percent of the portfolio: its average,
# lowest and highest value over the test period.

# %% [markdown]
# ## 3. Returns against the VaR lines

# %%
fig = charts.returns_with_var(tested_returns, var_99, confidence=0.99)
fig.savefig(FIGURES / "returns_with_var.png", dpi=150, bbox_inches="tight")

# %% [markdown]
# Each dot is a day when the portfolio lost more than its 99% VaR. Both VaR
# lines sit between about -1% and -2% in calm years and are hit repeatedly as
# the March 2020 crash unfolds. Only then do they step down, to -6.8%
# (historical) and about -4.3% (parametric), where they stay for a year until
# the crash days leave the 250-day window. The parametric line is breached
# more often than the historical one.

# %% [markdown]
# ## 4. Breach counts for the whole period
#
# The Kupiec proportion-of-failures test asks whether the breach rate is
# statistically different from the promised rate. A p-value below 0.05 rejects
# the model. The 95% VaR is included as a secondary check.

# %%
rows = []
for confidence in (0.99, 0.95):
    for method_name, method in METHODS.items():
        var = rolling_var(returns, method, confidence=confidence).loc[BACKTEST_START:]
        summary = backtest_summary(find_breaches(returns, var), confidence)
        rows.append({"confidence": f"{confidence:.0%}", "method": method_name, **summary})

overall = pd.DataFrame(rows).set_index(["confidence", "method"])
overall["breach_rate_%"] = overall.pop("breach_rate") * 100
overall["rejected_at_5%"] = overall["kupiec_p"] < 0.05
overall.round({"expected": 1, "breach_rate_%": 2, "kupiec_stat": 2})

# %% [markdown]
# At 99%, both methods had more breaches than the 32.6 expected: 55 for
# historical simulation and 89 for the parametric method, and the Kupiec test
# rejects both. At 95% the two methods are much closer to each other (184 and
# 192 breaches against 162.8 expected), and only the parametric one is
# rejected at the 5% level.

# %% [markdown]
# ## 5. Breaches by year and the Basel traffic light
#
# Regulators grade a bank's 99% VaR model on its breaches over the last 250
# trading days: 0 to 4 is the green zone, 5 to 9 yellow (more capital
# required), 10 or more red (the model is presumed to be wrong). A calendar
# year is 250 to 252 trading days, so each year gets a zone here.

# %%
by_year = {name: backtest_by_year(flags, 0.99) for name, flags in breaches_99.items()}

# Days and expected breaches are the same for both methods.
next(iter(by_year.values()))[["days", "expected"]].T

# %%
pd.concat(
    {name: table[["breaches", "kupiec_p", "basel_zone"]] for name, table in by_year.items()},
    axis=1,
)

# %%
counts = pd.DataFrame({name: table["breaches"] for name, table in by_year.items()})
fig = charts.breaches_by_year(counts, expected_per_year=2.5)
fig.savefig(FIGURES / "breaches_by_year.png", dpi=150, bbox_inches="tight")

# %%
zone_counts = pd.DataFrame(
    {name: table["basel_zone"].value_counts() for name, table in by_year.items()}
).reindex(["green", "yellow", "red"]).fillna(0).astype(int)
zone_counts

# %% [markdown]
# Breaches come in clusters, not at a steady 2.5 a year. The parametric VaR
# lands in the red zone in 2018, 2020 and 2022 (13, 15 and 17 breaches).
# Historical simulation never reaches the red zone, but it is in the yellow
# zone in seven of the thirteen years, with 9 breaches in 2020 and 8 in 2022.
# In quiet years such as 2016, 2017 and 2023 both methods have fewer breaches
# than expected.
#
# A single year is a small sample, so the yearly Kupiec p-values are weak
# evidence on their own. A year with zero breaches (historical simulation,
# 2016) is also "rejected", for being too cautious.

# %% [markdown]
# ## 6. A closer look at 2020 and 2022

# %%
fig = charts.stress_years(returns, var_99, years=(2020, 2022))
fig.savefig(FIGURES / "stress_years.png", dpi=150, bbox_inches="tight")

# %% [markdown]
# The two panels have different vertical scales. In 2020 nearly all breaches
# fall in the five weeks from 24 February: the VaR lines were still set by the
# calm of 2019 when the losses arrived, and the worst day (12 March, -10.0%)
# was several times the VaR. In 2022 there was no single crash. Most breaches
# fall between January and June, as losses of roughly 1.5% to 2.5% kept
# landing beyond a VaR that had dropped back to calm-market levels once March
# 2020 left the window.

# %% [markdown]
# ## 7. Findings
#
# - Both methods were exceeded more often than they promise. A 99% VaR should be exceeded on about 1 day in 100, which is 32.6 of the 3,255 days tested. The historical method was exceeded on 55 days (1.69%) and the normal-distribution method on 89 (2.73%). Kupiec's test rejects both.
#
# - The normal-distribution method fails worse, and mostly in the far tail. At 99% it has 89 breaches against 55 for the historical method. At 95% the two are close (192 and 184, against 162.8 expected), and the historical method passes Kupiec's test (p = 0.094). Large losses happen more often than a normal distribution allows.
#
# - The breaches come in clusters. The normal-distribution VaR lands in the Basel red zone in 2018, 2020 and 2022, with 13, 15 and 17 breaches against about 2.5 expected. In 2016, 2017 and 2019 both methods are green.
#
# - The models are slow more than they are wrong. On 12 March 2020 the portfolio lost 10.0%, against a VaR of 2.3% (historical) and 2.0% (normal). After the crash the historical VaR rose to 6.8% and stayed there until March 2021. A 250-day window learns about a crisis only after it has happened, and then takes a year to forget it.

# %% [markdown]
# ## 8. Limitations
#
# - One assumed portfolio with fixed weights and daily rebalancing. Real
#   holdings drift, and a different mix would give different counts.
# - ETF market prices, not net asset values. The bond ETF (ZAG.TO) shows a
#   9.7% fall on 18 March 2020 and an 8.1% rebound the next day. Bond ETFs were
#   widely reported to trade well below the value of their bonds that week, so
#   part of that swing is a pricing effect, not a change in the bonds' value.
# - Yahoo Finance adjusted prices are free and unaudited.
# - The Kupiec test only counts breaches. It ignores how large they were and
#   whether they came in clusters.
# - With a 250-day window, the 1% historical quantile rests on the three or
#   four worst days, so it is a noisy estimate.

# %% [markdown]
# ## 9. Next steps
#
# **TODO(you), stretch goal 1: Expected Shortfall.** VaR says how often losses
# pass the line, not how bad they are beyond it. Compute the average loss on
# the worst days of each window and compare it with the average loss on breach
# days. Starting notes are at the bottom of `var_reality_check/var.py`.
#
# **TODO(you), stretch goal 2: volatility that reacts faster.** Replace the
# equal-weighted 250-day standard deviation with EWMA volatility, or scale the
# historical returns by it (volatility-weighted historical simulation), and
# re-run sections 4 to 6. Does 2020 leave the red zone?
