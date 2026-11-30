# Stock Prices

## Prerequisites

- The CTTI (AACT) pipe-delimited flat files, in the folder passed as `--data_path` (`--CTTI_PATH` is the old name and still works). `download_ctti.py` at the repository root downloads the newest snapshot through the AACT API; it needs an API key from a free AACT account in `AACT_API_KEY`.
- `pip install yfinance` for `get_stocks.py`.

## Stock price slopes: `get_stocks.py`

Create `tickers.csv` with the sponsor names in a `name` column and their tickers in a `Ticker` column. The sponsor names must match the CTTI `sponsors.txt` names (the match ignores case).

```bash
python stock_price/get_stocks.py --data_path=<ctti_dir> --TICKERS_PATH=./tickers.csv \
    --SAVE_STOCKS_PATH=./stock_data.csv.zip --SAVE_STOCKS_SLOPES_PATH=./stock_labels.csv
```

The script runs two steps:

1. It downloads the full daily price history of every ticker from Yahoo Finance and saves it to `--SAVE_STOCKS_PATH` (a zipped CSV with a `Ticker` and a `name` column added).
2. It reads `sponsors.txt` and `studies.txt` from `--data_path` and, for each trial of a sponsor with a price history, computes the 5-day simple moving average of the closing price and its slope over the 7 trading days after the trial's completion date. Trials with fewer than 7 trading days of prices after completion are dropped. The result, one row per sponsor and trial with a `Slope` column, goes to `--SAVE_STOCKS_SLOPES_PATH`. A positive slope votes for success.
