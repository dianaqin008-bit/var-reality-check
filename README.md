# VaR Reality Check

A notebook that tests whether Value-at-Risk held up on a typical Canadian student ETF portfolio, from 2014 to 2026.

![Breaches of the 99% VaR by year](figures/breaches_by_year.png)

## The question

A 99% one-day Value-at-Risk (VaR) is the loss a portfolio should exceed on only 1 day in 100. How often did the actual daily loss exceed it, especially in 2020 and 2022, and which method failed worst? Checking a risk model against what really happened is called backtesting, and it is a core job of a bank's market risk and model validation teams.

## Findings

- Both methods were exceeded more often than they promise. A 99% VaR should be exceeded on about 1 day in 100, which is 32.6 of the 3,255 days tested. The historical method was exceeded on 55 days (1.69%) and the normal-distribution method on 89 (2.73%). Kupiec's test rejects both.
- The normal-distribution method fails worse, and mostly in the far tail. At 99% it has 89 breaches against 55 for the historical method. At 95% the two are close (192 and 184, against 162.8 expected), and the historical method passes Kupiec's test (p = 0.094). Large losses happen more often than a normal distribution allows.
- The breaches come in clusters. The normal-distribution VaR lands in the Basel red zone in 2018, 2020 and 2022, with 13, 15 and 17 breaches against about 2.5 expected. In 2016, 2017 and 2019 both methods are green.
- The models are slow more than they are wrong. On 12 March 2020 the portfolio lost 10.0%, against a VaR of 2.3% (historical) and 2.0% (normal). After the crash the historical VaR rose to 6.8% and stayed there until March 2021. A 250-day window learns about a crisis only after it has happened, and then takes a year to forget it.

## Results from the first run (2026-12-20)

Portfolio (an assumption): 40% VFV.TO, 30% XIU.TO, 20% ZEB.TO, 10% ZAG.TO, rebalanced daily. Prices from 2012-11-08 to 2026-12-18. VaR from a rolling 250-day window, tested on 3,255 trading days from 2014-01-02 to 2026-12-18.

| Confidence | Method | Breaches | Expected | Breach rate | Kupiec p-value | Rejected at 5% |
|---|---|---|---|---|---|---|
| 99% | Historical simulation | 55 | 32.6 | 1.69% | 0.0003 | Yes |
| 99% | Parametric (normal) | 89 | 32.6 | 2.73% | below 0.0001 | Yes |
| 95% | Historical simulation | 184 | 162.8 | 5.65% | 0.094 | No |
| 95% | Parametric (normal) | 192 | 162.8 | 5.90% | 0.022 | Yes |

Breaches of the 99% VaR by year (about 2.5 expected), with the Basel traffic-light zone:

| Year | Historical simulation | Parametric (normal) |
|---|---|---|
| 2014 | 5 (yellow) | 7 (yellow) |
| 2015 | 6 (yellow) | 7 (yellow) |
| 2016 | 0 (green) | 2 (green) |
| 2017 | 1 (green) | 2 (green) |
| 2018 | 7 (yellow) | 13 (red) |
| 2019 | 1 (green) | 3 (green) |
| 2020 | 9 (yellow) | 15 (red) |
| 2021 | 2 (green) | 4 (green) |
| 2022 | 8 (yellow) | 17 (red) |
| 2023 | 2 (green) | 1 (green) |
| 2024 | 5 (yellow) | 5 (yellow) |
| 2025 | 4 (green) | 7 (yellow) |
| 2026 | 5 (yellow) | 6 (yellow) |

- The worst day was 12 March 2020: the portfolio lost 10.0%. The 99% VaR set for that day was 2.3% (historical) and 2.0% (parametric).
- After the crash the VaR rose to 6.8% (historical) and about 4.3% (parametric) and stayed there until March 2021.

Caveats: this is one assumed portfolio, so the counts would differ for another mix. A single year is a small sample (2.5 expected breaches), so yearly counts are noisy. 2026 covers 244 trading days, to 18 December. Prices are Yahoo Finance adjusted closes, which are free and unaudited.

![Daily returns against each VaR line](figures/returns_with_var.png)

![A closer look at 2020 and 2022](figures/stress_years.png)

## Run it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab notebooks/analysis.ipynb
```

The first run downloads the prices from Yahoo Finance, which takes about a minute, and saves them on your machine. After that the notebook runs offline. Run the tests:

```bash
pytest
```

`notebooks/analysis.py` is the source of the notebook (plain Python, easy to review in git). After editing it, rebuild the notebook with its outputs:

```bash
jupytext --to ipynb notebooks/analysis.py
jupyter nbconvert --to notebook --execute --inplace notebooks/analysis.ipynb
```

To rebuild or extend the data (needs internet): move `END_DATE` in `var_reality_check/prices.py`, then run `python download_data.py`.

## How it works

| File | What it does |
|---|---|
| `var_reality_check/prices.py` | Downloads adjusted prices from Yahoo Finance and saves a copy on your machine |
| `var_reality_check/portfolio.py` | The portfolio weights and its daily returns |
| `var_reality_check/var.py` | Historical and parametric VaR, rolled over a 250-day window |
| `var_reality_check/backtest.py` | Breach counts, the Kupiec test, the Basel traffic light |
| `var_reality_check/charts.py` | Builds the matplotlib charts |
| `notebooks/analysis.py` / `.ipynb` | The report: data, method, charts, tables |
| `download_data.py` | Rebuilds `data/processed/prices.csv` |
| `tests/` | Checks the math against hand-computed and published values |

**The two VaR methods.** Each day, both look at the previous 250 daily returns. Historical simulation takes the 1% quantile of those returns directly. The parametric method measures their mean and standard deviation and assumes a normal distribution: `VaR = -(mean - 2.326 * std)` at 99%.

**No look-ahead.** The VaR for day *t* uses returns up to day *t-1* only, the way a risk manager would have set it the evening before. `rolling_var` shifts each estimate forward one day, and a test confirms that changing day *t*'s return does not move day *t*'s VaR.

**Backtesting.** A breach is a day whose loss is bigger than that day's VaR. A 99% VaR should be breached on 1% of days.

- The **Kupiec proportion-of-failures test** is a likelihood-ratio test of whether the observed breach rate is consistent with the promised one. A p-value below 0.05 rejects the model. It rejects for too many breaches and for too few.
- The **Basel traffic light** grades a 99% VaR on its breaches in 250 trading days: 0 to 4 green, 5 to 9 yellow, 10 or more red.

## Data

Daily prices from [Yahoo Finance](https://finance.yahoo.com) through the [`yfinance`](https://github.com/ranaroussi/yfinance) package, which is free and needs no key. The field used is the dividend-adjusted close (`auto_adjust=True`), so daily changes are total returns.

| Ticker | Fund | Weight | First date on Yahoo |
|---|---|---|---|
| `VFV.TO` | Vanguard S&P 500 Index ETF | 40% | 2012-11-08 |
| `XIU.TO` | iShares S&P/TSX 60 Index ETF | 30% | 1999-10-04 |
| `ZEB.TO` | BMO Equal Weight Banks Index ETF | 20% | 2010-04-20 |
| `ZAG.TO` | BMO Aggregate Bond Index ETF | 10% | 2010-01-25 |

The sample starts on VFV.TO's first date. XEQT.TO was left out because it only started in August 2019, too late to have 250 days of history before March 2020.

No price data is stored in this repository, because Yahoo's terms cover personal use and do not clearly allow passing its data on. The notebook downloads the prices on its first run, caches the raw files in `data/raw/` and saves one small table, `data/processed/prices.csv` (3,542 rows). The sample is pinned to 2012-11-08 to 2026-12-18 so everyone gets the same days.

## Limitations

- One assumed portfolio at fixed weights, rebalanced every day. Real holdings drift.
- ETF market prices, not net asset values. The bond ETF shows a 9.7% fall on 18 March 2020 and an 8.1% rebound the next day, part of which is a pricing effect.
- Adjusted prices from Yahoo change slightly each time a new distribution is paid, so a fresh download can differ from the numbers above in the last decimal.
- The Kupiec test only counts breaches. It ignores how large they were and whether they came in clusters.
- With 250 days, the 1% historical quantile rests on the three or four worst days in the window.
- The Basel zones are applied to calendar years of 250 to 252 days (244 in 2026), not to a bank's actual rolling 250-day count.

## Roadmap

- [x] Historical and parametric VaR on a rolling window, with a no-look-ahead test
- [x] Breach counts overall and by year, Kupiec test, Basel traffic light
- [x] Charts and an executed notebook
- [x] Write the Findings section
- [ ] Expected Shortfall: how bad are losses beyond the VaR?
- [ ] EWMA or volatility-weighted historical VaR: does a faster model fix 2020?
- [ ] Christoffersen test for clustered breaches
