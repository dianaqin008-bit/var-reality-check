"""Download ETF prices from Yahoo Finance and keep a local copy.

Source: Yahoo Finance, through the free `yfinance` package (no key, no login).
Toronto-listed ETFs carry a `.TO` suffix.

We use the dividend-adjusted close. An ETF's price drops by the amount of each
distribution on the ex-dividend date, which is not a loss to the holder. The
adjusted series scales earlier prices so that its daily change is the total
return (price change plus distributions).

Two copies of the data are kept on your machine. Neither is committed, because
Yahoo's terms cover personal use and do not clearly allow passing its data on:
  - data/raw/        one CSV per ticker exactly as downloaded
  - data/processed/  one small table of adjusted closes that the notebook reads

The first run downloads the prices (about a minute); later runs read the saved table.
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
PRICES_FILE = PROJECT_DIR / "data" / "processed" / "prices.csv"

# The sample is pinned so that everyone who runs the project gets the same numbers.
START_DATE = "2012-11-08"  # first trading day of VFV.TO, the youngest ETF used
END_DATE = "2026-12-18"  # last complete trading day when the data was saved


def tidy_history(history: pd.DataFrame, ticker: str) -> pd.Series:
    """Turn one raw Yahoo history table into a date-indexed adjusted close.

    The raw index looks like '2020-03-12 00:00:00-04:00'. Only the calendar
    date matters for daily data, so we keep the first ten characters.
    """
    dates = pd.to_datetime([str(stamp)[:10] for stamp in history.index])
    close = pd.Series(history["Close"].to_numpy(dtype=float), index=dates, name=ticker)
    close.index.name = "date"
    return close.dropna().sort_index()


def download_history(
    ticker: str,
    start: str = START_DATE,
    end: str = END_DATE,
    raw_dir: Path = RAW_DIR,
    attempts: int = 3,
) -> pd.DataFrame:
    """Raw daily history for one ticker, downloaded once and then read from disk."""
    raw_file = Path(raw_dir) / f"{ticker}_{start}_{end}.csv"
    if raw_file.exists():
        return pd.read_csv(raw_file, index_col=0)

    # Imported here so the tests and the notebook run without touching the network.
    import yfinance as yf

    # yfinance treats `end` as exclusive, so ask for one day more.
    day_after_end = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    history = pd.DataFrame()
    for attempt in range(attempts):
        # auto_adjust=True makes "Close" the dividend- and split-adjusted close.
        history = yf.Ticker(ticker).history(
            start=start, end=day_after_end, auto_adjust=True
        )
        if not history.empty:
            break
        time.sleep(2 * (attempt + 1))  # Yahoo rate-limits; wait longer each time
    if history.empty:
        raise RuntimeError(f"Yahoo Finance returned no data for {ticker}")

    raw_file.parent.mkdir(parents=True, exist_ok=True)
    history.to_csv(raw_file)
    return pd.read_csv(raw_file, index_col=0)


def build_price_table(
    tickers: list[str],
    start: str = START_DATE,
    end: str = END_DATE,
    raw_dir: Path = RAW_DIR,
) -> pd.DataFrame:
    """Adjusted closes for all tickers, one column each, on their common dates.

    A day is kept only if every ticker has a price for it. Otherwise a missing
    price would turn into a fake zero or a fake jump in the portfolio return.
    """
    columns = []
    for ticker in tickers:
        columns.append(tidy_history(download_history(ticker, start, end, raw_dir), ticker))
        time.sleep(1)  # be polite between requests
    return pd.concat(columns, axis=1, join="inner").sort_index()


def save_prices(prices: pd.DataFrame, path: Path = PRICES_FILE) -> None:
    """Write the processed table. Six decimals keeps the file small and exact enough."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    prices.round(6).to_csv(path, index_label="date")


def load_prices(path: Path = PRICES_FILE) -> pd.DataFrame:
    """Read the processed table saved by `save_prices`."""
    return pd.read_csv(path, index_col="date", parse_dates=True).sort_index()


def ensure_prices(tickers: list[str], path: Path = PRICES_FILE) -> pd.DataFrame:
    """The price table, downloaded from Yahoo Finance the first time it is needed."""
    if not Path(path).exists():
        print("No saved prices yet. Downloading from Yahoo Finance (about a minute)...")
        save_prices(build_price_table(tickers), path)
    return load_prices(path)
