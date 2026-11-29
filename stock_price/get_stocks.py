"""Stock price labeling function.

Downloads the full daily price history of each sponsor in TICKERS_PATH from Yahoo Finance, then, for every
trial of those sponsors, computes the slope of the 5-day simple moving average of the closing price over the
7 trading days after the trial's completion date.
"""
import pandas as pd
from tqdm import tqdm
from time import sleep
import argparse
import os

SMA_WINDOW = 5  # days in the simple moving average
SLOPE_DAYS = 7  # trading days after the completion date the slope spans


def get_stocks(TICKERS_PATH, SAVE_STOCKS_PATH):
    """Download the price history of every ticker in TICKERS_PATH (columns 'name' and 'Ticker') to a zipped CSV."""
    import yfinance as yf
    ticker_dict = pd.read_csv(TICKERS_PATH)

    historical_dataframes = []

    for _, row in tqdm(ticker_dict.iterrows(), total=len(ticker_dict), desc="Processing"):
        company = row['name']
        ticker = row['Ticker']

        stock = yf.Ticker(ticker)

        # Retrieve historical market data
        hist = stock.history(period="max")  # You can adjust the period as needed

        # Add ticker as a new column
        hist['Ticker'] = ticker
        hist['name'] = company

        print(f"Retrieved {len(hist)} rows of data for {company} ({ticker})")
        # Save historical data to list
        historical_dataframes.append(hist)
        sleep(1)  # Be nice to Yahoo Finance API

    # Combine all historical dataframes into one
    all_data = pd.concat(historical_dataframes)

    # Move the Date index into a column
    all_data.reset_index(inplace=True)

    all_data.to_csv(SAVE_STOCKS_PATH, index=False, compression='zip')

def calculate_sma_slope(df, name, given_date, window_size, days):
    """
    Calculate the slope of Simple Moving Average (SMA) within a specified number of days from a given date for a given sponsor.

    Parameters:
    - df: DataFrame containing historical stock prices with 'Date', 'name', and 'Close' columns.
    - name: sponsor name, matched against the 'name' column.
    - given_date: Date for which to calculate the slope of SMA within the specified window.
    - window_size: Number of days for the SMA window.
    - days: number of days after the trial completion date

    Returns:
    - slope: (SMA on day `days` - SMA on the first day after given_date) / window_size, or pd.NA when
      fewer than `days` prices follow given_date.
    """
    # Convert given_date to a Timestamp object if it's in string format
    if isinstance(given_date, str):
        given_date = pd.to_datetime(given_date, utc=True)

    # Filter DataFrame for the given sponsor
    df_ticker = df[df['name'] == name]

    if not isinstance(df_ticker['Date'].iloc[0], pd.Timestamp):
        df_ticker['Date'] = pd.to_datetime(df_ticker['Date'], utc=True)

    df_ticker = df_ticker.sort_values(by='Date')

    selected_dates = df_ticker['Close'][df_ticker['Date'] > given_date]

    # Calculate SMA using rolling method only for dates after the given date
    sma = selected_dates.rolling(window=window_size, min_periods = 1).mean()

    # Calculate the slope of SMA within the specified window after the given date
    if len(sma) < days:
        return pd.NA
    slope = (sma.iloc[days-1] - sma.iloc[0]) / window_size

    return slope

def process_stocks(CTTI_PATH, SAVE_STOCKS_PATH, SAVE_STOCKS_SLOPES_PATH):
    """Write one row per (sponsor, trial) with a stock price history and a defined slope, in column 'Slope'."""
    sponsors = pd.read_csv(os.path.join(CTTI_PATH, 'sponsors.txt'), sep='|')
    studies = pd.read_csv(os.path.join(CTTI_PATH, 'studies.txt'), sep='|')
    stocks_df = pd.read_csv(SAVE_STOCKS_PATH)

    stocks_df['Date'] = pd.to_datetime(stocks_df['Date'], utc=True)

    # sponsors are matched to stock histories by lowercased name
    sponsors['name'] = sponsors['name'].str.lower()
    stocks_df['name'] = stocks_df['name'].str.lower()

    sponsors = sponsors[sponsors['name'].isin(set(stocks_df['name']))]
    sponsors = pd.merge(sponsors, studies[['nct_id', 'completion_date']], on='nct_id', how='inner')
    sponsors['completion_date'] = pd.to_datetime(sponsors['completion_date'], utc=True)

    sponsor_stock_dict = dict(list(stocks_df.groupby('name')))
    tqdm.pandas()
    sponsors['Slope'] = sponsors.progress_apply(lambda row: calculate_sma_slope(sponsor_stock_dict[row['name']], row['name'], row['completion_date'], SMA_WINDOW, SLOPE_DAYS), axis=1)
    sponsors.dropna(subset=['Slope'], inplace=True)

    sponsors.to_csv(SAVE_STOCKS_SLOPES_PATH, index=False)

def build_parser():
    parser = argparse.ArgumentParser(description='Download sponsor stock prices and compute the post-completion stock price slope of each trial.')
    parser.add_argument('--data_path', '--CTTI_PATH', dest='data_path', type=str, default='../CTTI/',
                        help='folder with the CTTI sponsors.txt and studies.txt (--CTTI_PATH is the old name)')
    parser.add_argument('--TICKERS_PATH', type=str, default='./tickers.csv', help="CSV with the sponsor 'name' and its 'Ticker'")
    parser.add_argument('--SAVE_STOCKS_PATH', type=str, default='./stock_data.csv.zip', help='output: zipped CSV of the price histories')
    parser.add_argument('--SAVE_STOCKS_SLOPES_PATH', type=str, default='./stock_labels.csv', help="output: CSV of trials with their 'Slope'")
    return parser

if __name__ == '__main__':
    args = build_parser().parse_args()

    get_stocks(args.TICKERS_PATH, args.SAVE_STOCKS_PATH)
    process_stocks(args.data_path, args.SAVE_STOCKS_PATH, args.SAVE_STOCKS_SLOPES_PATH)
