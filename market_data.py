"""Historical market data retrieval; no keys or private data committed to GitHub."""
import io
import numpy as np
import pandas as pd

BANKS = ['IOB', 'Bank of Baroda', 'PNB', 'Indian Bank']
TICKERS = dict(zip(BANKS, ['IOB.NS', 'BANKBARODA.NS', 'PNB.NS', 'INDIANB.NS']))

def validate_returns(r):
    r = r.copy()
    r.index = pd.DatetimeIndex(pd.to_datetime(r.index, errors='raise')).tz_localize(None).normalize()
    if r.index.duplicated().any():
        raise ValueError('Duplicate dates in daily data.')
    missing = set(BANKS) - set(r.columns)
    if missing:
        raise ValueError('Missing bank columns: ' + ', '.join(sorted(missing)))
    r = r[BANKS].apply(pd.to_numeric, errors='raise').sort_index()
    if not np.isfinite(r.to_numpy()).all() or (r <= -1).any().any():
        raise ValueError('Returns must be finite and greater than -100%.')
    if len(r) < 100:
        raise ValueError('Please select at least 100 common trading observations.')
    return r

def from_upload(contents, filename, period, units='Percentage points'):
    """Read original Lambda workbook's Returns tabs or CSV with matching bank columns."""
    buffer = io.BytesIO(contents)
    if filename.lower().endswith('.xlsx'):
        sheet = 'Returns_1_Year' if period == '1 Year' else 'Returns_5_Years'
        book = pd.ExcelFile(buffer, engine='openpyxl')
        if sheet not in book.sheet_names:
            if len(book.sheet_names) == 1:
                sheet = book.sheet_names[0]
            else:
                raise ValueError(f'Workbook needs a sheet called {sheet}, or one sheet with Date + four bank columns.')
        df = book.parse(sheet)
    else:
        df = pd.read_csv(buffer)
    df.columns = df.columns.astype(str).str.strip()
    if 'Date' not in df:
        raise ValueError('Missing Date column.')
    missing = set(BANKS) - set(df.columns)
    if missing: raise ValueError('Missing bank columns: ' + ', '.join(sorted(missing)))
    r = df.set_index('Date')[BANKS].apply(pd.to_numeric, errors='raise')
    r = validate_returns(r / 100 if units == 'Percentage points' else r)
    if period == '1 Year':
        r = r.loc[r.index > r.index.max() - pd.DateOffset(years=1)]
    else:
        r = r.loc[r.index > r.index.max() - pd.DateOffset(years=5)]
    return validate_returns(r)

def close_frame(raw):
    """Normalize multi-ticker yfinance daily adjusted close output without hardcoding ordering."""
    if raw is None or raw.empty:
        raise ValueError('Yahoo Finance returned no daily prices. Try again or use the file upload.')
    if isinstance(raw.columns, pd.MultiIndex):
        level = next((i for i in range(raw.columns.nlevels)
                      if 'Close' in raw.columns.get_level_values(i)), None)
        if level is None:
            raise ValueError('Close prices not found in Yahoo Finance output.')
        close = raw.xs('Close', axis=1, level=level)
    else:
        raise ValueError('Expected four ticker columns from Yahoo Finance.')
    if isinstance(close.columns, pd.MultiIndex):
        raise ValueError('Unexpected multi-level price columns.')
    missing = [ticker for ticker in TICKERS.values() if ticker not in close or close[ticker].dropna().empty]
    if missing:
        raise ValueError('Missing price history for '+', '.join(missing)+'. Try again or upload a data file.')
    close = close[list(TICKERS.values())].rename(columns={v:k for k,v in TICKERS.items()})
    close.index = pd.DatetimeIndex(close.index).tz_localize(None).normalize()
    close = close.sort_index()
    close = close.dropna(how='all')
    if (close.dropna() <= 0).any().any() or close.index.duplicated().any():
        raise ValueError('Yahoo Finance response contains invalid price data.')
    return close

def from_yahoo(start, end):
    """End date inclusive in UI; yfinance end is exclusive. Delayed/EOD data, not live execution."""
    import yfinance as yf
    end_exclusive = pd.Timestamp(end) + pd.Timedelta(days=1)
    raw = yf.download(list(TICKERS.values()), start=str(start), end=end_exclusive.strftime('%Y-%m-%d'),
                      interval='1d', auto_adjust=True, group_by='column', progress=False,
                      threads=False, timeout=15, multi_level_index=True)
    close = close_frame(raw)
    # Calculate each stock's adjacent daily return first; retain common valid days.
    # Never forward-fill or treat a multi-day gap as one aligned daily return.
    returns = close.pct_change(fill_method=None).dropna(how='any')
    returns = validate_returns(returns)
    return close.dropna(how='any'), returns
