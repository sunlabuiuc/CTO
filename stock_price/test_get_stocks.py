import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import importlib
import types

import numpy as np
import pandas as pd
import pytest

HISTORY_COLUMNS = ['Open', 'High', 'Low', 'Close', 'Volume', 'Dividends', 'Stock Splits']


def make_history(n, start='2020-01-01', first_close=10.0):
    """A yfinance-style history frame: DatetimeIndex named 'Date' plus price columns."""
    index = pd.date_range(start, periods=n, freq='D', tz='America/New_York', name='Date')
    close = first_close + np.arange(n, dtype=float)
    return pd.DataFrame({col: close for col in HISTORY_COLUMNS}, index=index)


@pytest.fixture
def fake_yfinance(monkeypatch):
    calls = []
    yf = types.ModuleType('yfinance')

    class Ticker:
        def __init__(self, symbol):
            self.symbol = symbol

        def history(self, period):
            calls.append((self.symbol, period))
            return make_history(3 if self.symbol == 'AAA' else 2)
    yf.Ticker = Ticker
    monkeypatch.setitem(sys.modules, 'yfinance', yf)
    return calls


@pytest.fixture
def gs(fake_yfinance, monkeypatch):
    monkeypatch.delitem(sys.modules, 'get_stocks', raising=False)
    module = importlib.import_module('get_stocks')
    monkeypatch.setattr(module, 'sleep', lambda seconds: None)
    return module


def prices(name, closes, start='2020-01-01'):
    dates = pd.date_range(start, periods=len(closes), freq='D', tz='UTC')
    return pd.DataFrame({'Date': dates, 'Close': closes, 'name': name})


def test_sma_slope_on_linear_prices(gs):
    df = prices('acme', [10.0 + i for i in range(20)])
    # Closes after 2020-01-05 are 15, 16, ...; the 5-day SMA (min_periods=1) at
    # positions 0 and 6 is 15 and 19, and the slope divides by the window size.
    slope = gs.calculate_sma_slope(df, 'acme', pd.Timestamp('2020-01-05', tz='UTC'), 5, 7)
    assert slope == pytest.approx((19 - 15) / 5)


def test_sma_slope_accepts_string_date_and_string_dates_in_frame(gs):
    df = prices('acme', [10.0 + i for i in range(20)])
    df['Date'] = df['Date'].astype(str)
    assert gs.calculate_sma_slope(df, 'acme', '2020-01-05', 5, 7) == pytest.approx(0.8)


def test_sma_slope_filters_by_name_and_sorts_by_date(gs):
    acme = prices('acme', [10.0 + i for i in range(20)])
    other = prices('other', [100.0 - i for i in range(20)])
    df = pd.concat([acme, other]).sample(frac=1, random_state=0)
    assert gs.calculate_sma_slope(df, 'acme', '2020-01-05', 5, 7) == pytest.approx(0.8)
    assert gs.calculate_sma_slope(df, 'other', '2020-01-05', 5, 7) == pytest.approx(-0.8)


def test_sma_slope_excludes_the_given_date_itself(gs):
    df = prices('acme', [0.0, 0.0, 0.0, 0.0, 0.0, 50.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    # The 50 on 2020-01-06 is excluded when the given date is that same day.
    assert gs.calculate_sma_slope(df, 'acme', '2020-01-06', 5, 3) == 0
    assert gs.calculate_sma_slope(df, 'acme', '2020-01-05', 5, 3) == pytest.approx((50 / 3 - 50) / 5)


def test_sma_slope_is_missing_when_too_few_days_follow(gs):
    df = prices('acme', [10.0 + i for i in range(10)])
    assert gs.calculate_sma_slope(df, 'acme', '2020-01-05', 5, 6) is pd.NA
    assert gs.calculate_sma_slope(df, 'acme', '2020-01-05', 5, 5) == pytest.approx((17 - 15) / 5)


def test_get_stocks_writes_zipped_history_for_each_ticker(tmp_path, gs, fake_yfinance):
    tickers = tmp_path / 'tickers.csv'
    pd.DataFrame({'name': ['Acme Pharma', 'Beta Bio'], 'Ticker': ['AAA', 'BBB']}).to_csv(tickers, index=False)
    out = tmp_path / 'stock_data.csv.zip'

    gs.get_stocks(str(tickers), str(out))

    assert fake_yfinance == [('AAA', 'max'), ('BBB', 'max')]
    df = pd.read_csv(out)
    assert list(df.columns) == ['Date'] + HISTORY_COLUMNS + ['Ticker', 'name']
    assert df['Ticker'].tolist() == ['AAA'] * 3 + ['BBB'] * 2
    assert df['name'].tolist() == ['Acme Pharma'] * 3 + ['Beta Bio'] * 2
    assert df['Close'].tolist() == [10.0, 11.0, 12.0, 10.0, 11.0]
    assert df['Date'].iloc[0] == '2020-01-01 00:00:00-05:00'


def test_process_stocks_writes_slopes_per_sponsor_trial(tmp_path, gs):
    ctti = tmp_path / 'ctti'
    ctti.mkdir()
    pd.DataFrame({
        'id': [1, 2, 3, 4, 5],
        'nct_id': ['NCT01', 'NCT02', 'NCT03', 'NCT04', 'NCT05'],
        'agency_class': ['INDUSTRY'] * 5,
        'lead_or_collaborator': ['lead'] * 5,
        'name': ['Acme Pharma', 'ACME PHARMA', 'Beta Bio', 'Gamma Inc', 'Acme Pharma'],
    }).to_csv(ctti / 'sponsors.txt', sep='|', index=False)
    pd.DataFrame({
        'nct_id': ['NCT01', 'NCT02', 'NCT03', 'NCT04', 'NCT05'],
        'completion_date': ['2020-01-05', '2020-01-10', '2020-01-05', '2020-01-05', None],
        'overall_status': ['COMPLETED'] * 5,
    }).to_csv(ctti / 'studies.txt', sep='|', index=False)
    stocks = pd.concat([prices('Acme Pharma', [10.0 + i for i in range(15)]),
                        prices('Beta Bio', [50.0 - i for i in range(30)])])
    stocks_path = tmp_path / 'stock_data.csv.zip'
    stocks.to_csv(stocks_path, index=False, compression='zip')
    out = tmp_path / 'stock_labels.csv'

    gs.process_stocks(str(ctti) + '/', str(stocks_path), str(out))

    df = pd.read_csv(out)
    assert list(df.columns) == ['id', 'nct_id', 'agency_class', 'lead_or_collaborator', 'name',
                                'completion_date', 'Slope']
    # NCT02 has too few prices after its completion date, NCT04's sponsor has no
    # stock data and NCT05 has no completion date.
    assert df['nct_id'].tolist() == ['NCT01', 'NCT03']
    assert df['name'].tolist() == ['acme pharma', 'beta bio']
    assert df['Slope'].tolist() == pytest.approx([0.8, -0.8])


def test_parser_defaults(gs):
    args = gs.build_parser().parse_args([])
    assert vars(args) == {'CTTI_PATH': '../CTTI/', 'TICKERS_PATH': './tickers.csv',
                          'SAVE_STOCKS_PATH': './stock_data.csv.zip', 'SAVE_STOCKS_SLOPES_PATH': './stock_labels.csv'}


def test_module_imports_without_yfinance(monkeypatch):
    monkeypatch.setitem(sys.modules, 'yfinance', None)  # makes `import yfinance` fail
    monkeypatch.delitem(sys.modules, 'get_stocks', raising=False)
    module = importlib.import_module('get_stocks')
    assert (module.SMA_WINDOW, module.SLOPE_DAYS) == (5, 7)
