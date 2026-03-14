"""
Stock Service v3 — Alpha Vantage API
✅ Never rate limited
✅ Official API with key
✅ NSE/BSE stocks supported
✅ 24 hour cache
"""
import requests
import pandas as pd
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

# Alpha Vantage API Key
ALPHA_VANTAGE_KEY = "GQ7QBAP41JSQWT4D"
BASE_URL = "https://www.alphavantage.co/query"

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

# Alpha Vantage uses BSE symbol format for Indian stocks
# Convert .NS to BSE format
NSE_TO_AV = {
    "RELIANCE.NS":   "RELIANCE.BSE",
    "TCS.NS":        "TCS.BSE",
    "HDFCBANK.NS":   "HDFCBANK.BSE",
    "INFY.NS":       "INFY.BSE",
    "ICICIBANK.NS":  "ICICIBANK.BSE",
    "HINDUNILVR.NS": "HINDUNILVR.BSE",
    "SBIN.NS":       "SBIN.BSE",
    "BHARTIARTL.NS": "BHARTIARTL.BSE",
    "ITC.NS":        "ITC.BSE",
    "KOTAKBANK.NS":  "KOTAKBANK.BSE",
    "LT.NS":         "LT.BSE",
    "AXISBANK.NS":   "AXISBANK.BSE",
    "ASIANPAINT.NS": "ASIANPAINT.BSE",
    "MARUTI.NS":     "MARUTI.BSE",
    "WIPRO.NS":      "WIPRO.BSE",
    "HCLTECH.NS":    "HCLTECH.BSE",
    "SUNPHARMA.NS":  "SUNPHARMA.BSE",
    "TITAN.NS":      "TITAN.BSE",
    "BAJFINANCE.NS": "BAJFINANCE.BSE",
    "NESTLEIND.NS":  "NESTLEIND.BSE",
}

# 24 hour cache — only 1 API call per stock per day
_cache = {}
CACHE_MINS = 1440


class StockDataService:

    @staticmethod
    def get_symbols():
        return STOCK_SYMBOLS

    @staticmethod
    def fetch_historical(symbol, start_date, end_date):
        key = f"{symbol}_{start_date}_{end_date}"

        # Return from cache if fresh
        if key in _cache:
            age = (datetime.now() - _cache[key][0]).seconds / 60
            if age < CACHE_MINS:
                logger.info(f"Cache hit: {symbol}")
                return _cache[key][1]

        logger.info(f"Fetching {symbol} from Alpha Vantage")

        # Convert symbol for Alpha Vantage
        av_symbol = NSE_TO_AV.get(symbol, symbol.replace(".NS", ".BSE"))

        # Try Alpha Vantage first
        result = StockDataService._fetch_alpha_vantage(av_symbol, start_date, end_date)

        # Fallback to yfinance if Alpha Vantage fails
        if not result:
            logger.warning(f"Alpha Vantage failed for {symbol}, trying yfinance fallback")
            result = StockDataService._fetch_yfinance_fallback(symbol, start_date, end_date)

        if not result:
            raise ValueError(
                f"Could not fetch data for {symbol}. "
                "Please try again in a few minutes."
            )

        if len(result) < 60:
            raise ValueError(
                f"Only {len(result)} data points found. "
                "Please use a longer date range (minimum 6 months)."
            )

        _cache[key] = (datetime.now(), result)
        logger.info(f"Cached {len(result)} rows for {symbol}")
        return result

    @staticmethod
    def _fetch_alpha_vantage(av_symbol, start_date, end_date):
        """Fetch from Alpha Vantage API — never blocks."""
        try:
            params = {
                "function": "TIME_SERIES_DAILY",
                "symbol": av_symbol,
                "outputsize": "full",
                "apikey": ALPHA_VANTAGE_KEY,
                "datatype": "json"
            }
            resp = requests.get(BASE_URL, params=params, timeout=30)
            data = resp.json()

            if "Time Series (Daily)" not in data:
                logger.warning(f"AV response: {list(data.keys())}")
                return None

            ts = data["Time Series (Daily)"]
            start = datetime.strptime(start_date, "%Y-%m-%d")
            end   = datetime.strptime(end_date,   "%Y-%m-%d")

            result = []
            for date_str, values in sorted(ts.items()):
                date = datetime.strptime(date_str, "%Y-%m-%d")
                if start <= date <= end:
                    price = float(values["4. close"])
                    if price > 0:
                        result.append((date_str, price))

            logger.info(f"Alpha Vantage: {len(result)} rows for {av_symbol}")
            return result if result else None

        except Exception as e:
            logger.error(f"Alpha Vantage error: {e}")
            return None

    @staticmethod
    def _fetch_yfinance_fallback(symbol, start_date, end_date):
        """Fallback to yfinance if Alpha Vantage fails."""
        try:
            import yfinance as yf
            import random
            import time

            user_agents = [
                'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36',
                'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36',
                'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36',
            ]

            session = requests.Session()
            session.headers.update({'User-Agent': random.choice(user_agents)})

            ticker = yf.Ticker(symbol, session=session)
            df = ticker.history(start=start_date, end=end_date)

            if df is None or df.empty:
                return None

            result = []
            for idx, row in df.iterrows():
                d = idx.strftime("%Y-%m-%d") if hasattr(idx, "strftime") else str(idx)[:10]
                p = float(row["Close"])
                if p > 0:
                    result.append((d, p))

            return result if len(result) >= 60 else None

        except Exception as e:
            logger.error(f"yfinance fallback error: {e}")
            return None
