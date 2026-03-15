"""
Stock Service v3 — Alpha Vantage + yfinance fallback
"""
import requests
import pandas as pd
import logging
import time
import random
from datetime import datetime

logger = logging.getLogger(__name__)

ALPHA_VANTAGE_KEY = "TIO7SAPM9TZANBTU"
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

# Alpha Vantage symbol format for NSE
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

_cache = {}
CACHE_MINS = 1440  # 24 hours

USER_AGENTS = [
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/119.0.0.0 Safari/537.36',
    'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36',
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:121.0) Gecko/20100101 Firefox/121.0',
]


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

        logger.info(f"Fetching {symbol}")
        result = None

        # Method 1 — Alpha Vantage
        result = StockDataService._alpha_vantage(symbol, start_date, end_date)

        # Method 2 — yfinance with long wait
        if not result:
            logger.warning(f"Alpha Vantage failed, trying yfinance...")
            result = StockDataService._yfinance(symbol, start_date, end_date)

        if not result or len(result) < 60:
            raise ValueError(
                f"Could not fetch data for {symbol}. "
                "Yahoo Finance rate limited — please wait 1 hour and try again. "
                "This will NOT happen on EC2 (fresh IP)."
            )

        _cache[key] = (datetime.now(), result)
        logger.info(f"Cached {len(result)} rows for {symbol}")
        return result

    @staticmethod
    def _alpha_vantage(symbol, start_date, end_date):
        try:
            av_symbol = NSE_TO_AV.get(symbol, symbol.replace(".NS", ".BSE"))
            params = {
                "function": "TIME_SERIES_DAILY",
                "symbol": av_symbol,
                "outputsize": "full",
                "apikey": ALPHA_VANTAGE_KEY,
            }
            resp = requests.get(BASE_URL, params=params, timeout=30)
            data = resp.json()

            if "Time Series (Daily)" not in data:
                # Log the actual message for debugging
                if "Information" in data:
                    logger.warning(f"AV limit: {data['Information'][:100]}")
                elif "Note" in data:
                    logger.warning(f"AV note: {data['Note'][:100]}")
                return None

            ts = data["Time Series (Daily)"]
            start = datetime.strptime(start_date, "%Y-%m-%d")
            end   = datetime.strptime(end_date, "%Y-%m-%d")

            result = []
            for date_str in sorted(ts.keys()):
                date = datetime.strptime(date_str, "%Y-%m-%d")
                if start <= date <= end:
                    price = float(ts[date_str]["4. close"])
                    if price > 0:
                        result.append((date_str, price))

            logger.info(f"Alpha Vantage success: {len(result)} rows")
            return result if len(result) >= 60 else None

        except Exception as e:
            logger.error(f"Alpha Vantage error: {e}")
            return None

    @staticmethod
    def _yfinance(symbol, start_date, end_date):
        try:
            import yfinance as yf

            # Try with rotating sessions
            for attempt in range(3):
                try:
                    if attempt > 0:
                        wait = 10 + random.uniform(2, 5)
                        logger.info(f"Waiting {wait:.0f}s before retry {attempt+1}...")
                        time.sleep(wait)

                    session = requests.Session()
                    session.headers.update({
                        'User-Agent': random.choice(USER_AGENTS),
                        'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
                        'Accept-Language': 'en-US,en;q=0.5',
                    })

                    ticker = yf.Ticker(symbol, session=session)
                    df = ticker.history(start=start_date, end=end_date, auto_adjust=True)

                    if df is not None and not df.empty and len(df) >= 60:
                        result = []
                        for idx, row in df.iterrows():
                            d = idx.strftime("%Y-%m-%d")
                            p = float(row["Close"])
                            if p > 0:
                                result.append((d, p))
                        logger.info(f"yfinance success attempt {attempt+1}: {len(result)} rows")
                        return result

                except Exception as e:
                    logger.warning(f"yfinance attempt {attempt+1}: {e}")
                    continue

            return None

        except Exception as e:
            logger.error(f"yfinance error: {e}")
            return None