"""
Stock Service v3
Fix #14: Data cached — no re-downloading same stock
"""
import yfinance as yf
import pandas as pd
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

STOCK_SYMBOLS = [
    {"symbol": "RELIANCE.NS",   "name": "Reliance Industries"},
    {"symbol": "TCS.NS",        "name": "Tata Consultancy Services"},
    {"symbol": "HDFCBANK.NS",   "name": "HDFC Bank"},
    {"symbol": "INFY.NS",       "name": "Infosys"},
    {"symbol": "ICICIBANK.NS",  "name": "ICICI Bank"},
    {"symbol": "HINDUNILVR.NS", "name": "Hindustan Unilever"},
    {"symbol": "SBIN.NS",       "name": "State Bank of India"},
    {"symbol": "BHARTIARTL.NS", "name": "Bharti Airtel"},
    {"symbol": "ITC.NS",        "name": "ITC Limited"},
    {"symbol": "KOTAKBANK.NS",  "name": "Kotak Mahindra Bank"},
    {"symbol": "LT.NS",         "name": "Larsen & Toubro"},
    {"symbol": "AXISBANK.NS",   "name": "Axis Bank"},
    {"symbol": "ASIANPAINT.NS", "name": "Asian Paints"},
    {"symbol": "MARUTI.NS",     "name": "Maruti Suzuki"},
    {"symbol": "WIPRO.NS",      "name": "Wipro"},
    {"symbol": "HCLTECH.NS",    "name": "HCL Technologies"},
    {"symbol": "SUNPHARMA.NS",  "name": "Sun Pharmaceutical"},
    {"symbol": "TITAN.NS",      "name": "Titan Company"},
    {"symbol": "BAJFINANCE.NS", "name": "Bajaj Finance"},
    {"symbol": "NESTLEIND.NS",  "name": "Nestle India"},
]

# Fix #14 — in-memory data cache
_cache = {}
CACHE_MINS = 30


class StockDataService:

    @staticmethod
    def get_symbols():
        return STOCK_SYMBOLS

    @staticmethod
    def fetch_historical(symbol, start_date, end_date):
        key = f"{symbol}_{start_date}_{end_date}"
        if key in _cache:
            age = (datetime.now() - _cache[key][0]).seconds / 60
            if age < CACHE_MINS:
                logger.info(f"Cache hit: {symbol}")
                return _cache[key][1]

        logger.info(f"Fetching {symbol} {start_date}→{end_date}")
        df = None

        # Method 1
        try:
            t = yf.Ticker(symbol)
            df = t.history(start=start_date, end=end_date)
            if df is None or df.empty:
                df = None
        except Exception as e:
            logger.warning(f"M1 fail: {e}")
            df = None

        # Method 2
        if df is None or df.empty:
            try:
                df = yf.download(symbol, start=start_date, end=end_date,
                                 progress=False, auto_adjust=True,
                                 multi_level_index=False)
                if df is None or df.empty:
                    df = None
            except Exception as e:
                logger.warning(f"M2 fail: {e}")
                df = None

        if df is None or df.empty:
            raise ValueError(
                f"Could not fetch data for {symbol}. "
                "Check internet connection and try again."
            )

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        close_col = next((c for c in ["Close","close","Adj Close"] if c in df.columns), None)
        if not close_col:
            raise ValueError(f"No Close column for {symbol}. Columns: {list(df.columns)}")

        df = df[[close_col]].rename(columns={close_col: "Close"}).dropna()
        if len(df) < 60:
            raise ValueError(f"Only {len(df)} data points. Use a longer date range (min 6 months).")

        result = []
        for idx, row in df.iterrows():
            try:
                d = idx.strftime("%Y-%m-%d") if hasattr(idx, "strftime") else str(idx)[:10]
                p = float(row["Close"])
                if p > 0:
                    result.append((d, p))
            except Exception:
                continue

        _cache[key] = (datetime.now(), result)
        logger.info(f"Fetched {len(result)} rows for {symbol}")
        return result
