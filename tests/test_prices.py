import pandas as pd
import pytest

from var_reality_check.portfolio import WEIGHTS
from var_reality_check import prices as prices_module
from var_reality_check.prices import (
    PRICES_FILE,
    ensure_prices,
    load_prices,
    save_prices,
    tidy_history,
)
from var_reality_check.var import WINDOW

# SYNTHETIC rows in the shape of a raw Yahoo history file, deliberately out of
# order and with one missing close. No network is needed to run these tests.
RAW = pd.DataFrame(
    {"Open": [10.0, 10.2, 10.1], "Close": [10.3, 10.1, None], "Volume": [500, 400, 0]},
    index=[
        "2020-03-13 00:00:00-04:00",
        "2020-03-12 00:00:00-04:00",
        "2020-03-16 00:00:00-04:00",
    ],
)


def test_tidy_history_returns_sorted_dates_without_gaps():
    close = tidy_history(RAW, "TEST.TO")
    assert close.name == "TEST.TO"
    assert list(close.index) == [pd.Timestamp("2020-03-12"), pd.Timestamp("2020-03-13")]
    assert close.tolist() == [10.1, 10.3]


def test_save_and_load_round_trip(tmp_path):
    prices = pd.DataFrame(
        {"TEST.TO": [10.1, 10.3]}, index=pd.to_datetime(["2020-03-12", "2020-03-13"])
    )
    path = tmp_path / "prices.csv"
    save_prices(prices, path)
    loaded = load_prices(path)
    assert loaded["TEST.TO"].tolist() == pytest.approx([10.1, 10.3])
    assert list(loaded.index) == list(prices.index)


def test_ensure_prices_reads_the_saved_file_without_downloading(tmp_path, monkeypatch):
    path = tmp_path / "prices.csv"
    save_prices(pd.DataFrame({"TEST.TO": [10.1]}, index=pd.to_datetime(["2020-03-12"])), path)

    def no_download(*args, **kwargs):
        raise AssertionError("a saved file must not be downloaded again")

    monkeypatch.setattr(prices_module, "build_price_table", no_download)
    assert ensure_prices(["TEST.TO"], path)["TEST.TO"].tolist() == [10.1]


def test_ensure_prices_downloads_once_when_nothing_is_saved(tmp_path, monkeypatch):
    made_up = pd.DataFrame({"TEST.TO": [10.1, 10.3]}, index=pd.to_datetime(["2020-03-12", "2020-03-13"]))
    monkeypatch.setattr(prices_module, "build_price_table", lambda tickers: made_up)
    path = tmp_path / "processed" / "prices.csv"
    assert ensure_prices(["TEST.TO"], path)["TEST.TO"].tolist() == pytest.approx([10.1, 10.3])
    assert path.exists()


def test_saved_price_file_is_fit_for_the_backtest():
    """The real downloaded prices, checked for shape only. Skipped until they exist."""
    if not PRICES_FILE.exists():
        pytest.skip("no prices downloaded yet: run python download_data.py")
    prices = load_prices(PRICES_FILE)

    assert set(WEIGHTS) <= set(prices.columns)
    assert prices.notna().all().all()
    assert (prices > 0).all().all()
    assert prices.index.is_monotonic_increasing and prices.index.is_unique

    # At least one full window of history before the 2020 crash.
    assert len(prices.loc[:"2020-02-01"]) > WINDOW + 1
