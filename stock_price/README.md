# Stock Prices and Amendments

## Prerequisites

- The CTTI (AACT) pipe-delimited flat files, in the folder passed as `--data_path` (`--CTTI_PATH` is the old name and still works). AACT lists its snapshots at [aact.ctti-clinicaltrials.org/snapshots](https://aact.ctti-clinicaltrials.org/snapshots), which needs a free sign-in; `download_ctti.py --url <snapshot link>` at the repository root downloads one.
- `pip install yfinance` for `get_stocks.py`; `pip install selenium` and Firefox for `scrape_amendments.py`.

## Stock price slopes: `get_stocks.py`

Create `tickers.csv` with the sponsor names in a `name` column and their tickers in a `Ticker` column. The sponsor names must match the CTTI `sponsors.txt` names (the match ignores case).

```bash
python stock_price/get_stocks.py --data_path=<ctti_dir> --TICKERS_PATH=./tickers.csv \
    --SAVE_STOCKS_PATH=./stock_data.csv.zip --SAVE_STOCKS_SLOPES_PATH=./stock_labels.csv
```

The script runs two steps:

1. It downloads the full daily price history of every ticker from Yahoo Finance and saves it to `--SAVE_STOCKS_PATH` (a zipped CSV with a `Ticker` and a `name` column added).
2. It reads `sponsors.txt` and `studies.txt` from `--data_path` and, for each trial of a sponsor with a price history, computes the 5-day simple moving average of the closing price and its slope over the 7 trading days after the trial's completion date. Trials with fewer than 7 trading days of prices after completion are dropped. The result, one row per sponsor and trial with a `Slope` column, goes to `--SAVE_STOCKS_SLOPES_PATH`. A positive slope votes for success.

## Amendment counts: `scrape_amendments.py`

For drug or biological trials with a phase that started in the last `--years` years (default 2) and were not terminated, withdrawn or suspended, the script reads each trial's version history from clinicaltrials.gov and records how often the registration was amended. It writes `nct_id` and `amendment_count` to `--SAVE_PATH` (default `./amendment_counts.csv`), every 100 trials and at the end.

```bash
python stock_price/scrape_amendments.py --data_path=<ctti_dir> --SAVE_PATH=./amendment_counts.csv --years=2
```

The history is the JSON that a study page's history tab loads (`/api/int/studies/<nct_id>?history=true`). That endpoint is not part of the documented ClinicalTrials.gov API, and it answers 403 to clients that have not run the site's own scripts, so the script opens clinicaltrials.gov once in a headless Firefox and requests each history from inside that page, waiting a second between trials.

The count follows the history table the released counts were read from (between 7 December 2023 and 15 January 2024): the number of versions minus one, plus two when a version that passed QC review has unposted results events (results submitted but not posted). Versions added since then raise today's counts. `--as_of YYYY-MM-DD` counts only the versions and events dated on or before that day; `--as_of 2024-01-01` matched all 160 released counts we checked, while counting every version matched 138 of them.
