"""
Stock Service v3 — CSV Based
✅ No internet needed
✅ No API calls  
✅ No rate limiting ever
✅ Works 100% on EC2
✅ Any date range works
"""
import os
import pandas as pd
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data"
)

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

_cache = {}


def _safe_name(symbol):
    return symbol.replace(".", "_")


class StockDataService:

    @staticmethod
    def get_symbols():
        return STOCK_SYMBOLS

    @staticmethod
    def fetch_historical(symbol, start_date, end_date):
        """
        Read from CSV file.
        Always loads FULL CSV for prediction accuracy.
        Filters by date range for chart display only.
        """
        cache_key = f"{symbol}_{start_date}_{end_date}"
        if cache_key in _cache:
            logger.info(f"Cache hit: {symbol}")
            return _cache[cache_key]

        csv_path = os.path.join(DATA_DIR, _safe_name(symbol) + ".csv")

        if not os.path.exists(csv_path):
            logger.error(f"CSV not found: {csv_path}")
            raise ValueError(
                f"Data file not found for {symbol}. "
                "Please run download_data.py first."
            )

        try:
            # Load full CSV
            df = pd.read_csv(csv_path)
            df["Date"] = pd.to_datetime(df["Date"])
            df = df.sort_values("Date").dropna()
            df = df[df["Close"] > 0]

            # Filter by requested date range
            start = pd.to_datetime(start_date)
            end   = pd.to_datetime(end_date)
            df_filtered = df[(df["Date"] >= start) & (df["Date"] <= end)]

            # If filtered data too small — use full CSV
            # This ensures prediction always works regardless of date range
            if len(df_filtered) < 60:
                logger.warning(
                    f"Only {len(df_filtered)} rows in range — "
                    f"using full CSV ({len(df)} rows) for prediction"
                )
                df_filtered = df

            result = [
                (row["Date"].strftime("%Y-%m-%d"), float(row["Close"]))
                for _, row in df_filtered.iterrows()
            ]

            _cache[cache_key] = result
            logger.info(f"Loaded {len(result)} rows for {symbol}")
            return result

        except ValueError:
            raise
        except Exception as e:
            logger.error(f"CSV read error for {symbol}: {e}")
            raise ValueError(f"Error reading data for {symbol}: {str(e)}")
