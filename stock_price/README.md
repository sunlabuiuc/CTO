# Stock Prices and Amendments

## Prerequisites

- The CTTI (AACT) flat files from [CTTI](https://aact.ctti-clinicaltrials.org/download), in the folder passed as `--CTTI_PATH`.
- `pip install yfinance` for `get_stocks.py`; `pip install selenium` and Firefox for `scrape_amendments.py`.

## Stock price slopes: `get_stocks.py`

Create `tickers.csv` with the sponsor names in a `name` column and their tickers in a `Ticker` column. The sponsor names must match the CTTI `sponsors.txt` names (the match ignores case).

```bash
python stock_price/get_stocks.py --CTTI_PATH=<ctti_dir> --TICKERS_PATH=./tickers.csv \
    --SAVE_STOCKS_PATH=./stock_data.csv.zip --SAVE_STOCKS_SLOPES_PATH=./stock_labels.csv
```

The script runs two steps:

1. It downloads the full daily price history of every ticker from Yahoo Finance and saves it to `--SAVE_STOCKS_PATH` (a zipped CSV with a `Ticker` and a `name` column added).
2. It reads `sponsors.txt` and `studies.txt` from `--CTTI_PATH` and, for each trial of a sponsor with a price history, computes the 5-day simple moving average of the closing price and its slope over the 7 trading days after the trial's completion date. Trials with fewer than 7 trading days of prices after completion are dropped. The result, one row per sponsor and trial with a `Slope` column, goes to `--SAVE_STOCKS_SLOPES_PATH`. A positive slope votes for success.

`slope_calculation.ipynb` is the notebook version of step 2.

## Amendment counts: `scrape_amendments.py`

For drug or biological trials with a phase that started in the last `--years` years (default 2) and were not terminated, withdrawn or suspended, the script opens the trial's history tab on clinicaltrials.gov in a headless Firefox and records the number of the latest version. It writes `nct_id` and `amendment_count` to `--SAVE_PATH` (default `./amendment_counts.csv`), every 100 trials and at the end.

```bash
python stock_price/scrape_amendments.py --CTTI_PATH=<ctti_dir> --SAVE_PATH=./amendment_counts.csv --years=2
```
