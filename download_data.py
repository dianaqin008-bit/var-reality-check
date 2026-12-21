"""Download the ETF prices and save the small table the notebook reads.

Run with:  python download_data.py

The notebook does this by itself the first time it runs, so you only need this
script to rebuild or extend the data. To extend the sample, move END_DATE
forward in var_reality_check/prices.py and run this again.
"""

from var_reality_check.portfolio import WEIGHTS
from var_reality_check.prices import PRICES_FILE, build_price_table, save_prices

prices = build_price_table(list(WEIGHTS))
save_prices(prices)

print(f"Saved {len(prices)} trading days to {PRICES_FILE}")
print(f"From {prices.index[0]:%Y-%m-%d} to {prices.index[-1]:%Y-%m-%d}")
print(prices.tail(3))
