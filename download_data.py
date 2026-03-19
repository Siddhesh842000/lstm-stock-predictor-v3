"""
download_data.py — Run ONCE on your PC
Downloads historical data for all 20 stocks
Saves as CSV files in data/ folder
Docker image includes these CSV files
App reads from CSV — NO internet needed on EC2!
"""
import os
import time
import requests
import pandas as pd
from datetime import datetime

# Output folder
DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

# Date range — 3 years of data
START_DATE = "2022-01-01"
END_DATE   = "2024-12-31"

# Alpha Vantage key
AV_KEY = "TIO7SAPM9TZANBTU"
BASE_URL = "https://www.alphavantage.co/query"

STOCKS = [
    {"symbol": "RELIANCE.NS",   "av": "RELIANCE.BSE",   "name": "Reliance Industries"},
    {"symbol": "TCS.NS",        "av": "TCS.BSE",         "name": "TCS"},
    {"symbol": "HDFCBANK.NS",   "av": "HDFCBANK.BSE",   "name": "HDFC Bank"},
    {"symbol": "INFY.NS",       "av": "INFY.BSE",        "name": "Infosys"},
    {"symbol": "ICICIBANK.NS",  "av": "ICICIBANK.BSE",  "name": "ICICI Bank"},
    {"symbol": "HINDUNILVR.NS", "av": "HINDUNILVR.BSE", "name": "Hindustan Unilever"},
    {"symbol": "SBIN.NS",       "av": "SBIN.BSE",        "name": "SBI"},
    {"symbol": "BHARTIARTL.NS", "av": "BHARTIARTL.BSE", "name": "Bharti Airtel"},
    {"symbol": "ITC.NS",        "av": "ITC.BSE",         "name": "ITC"},
    {"symbol": "KOTAKBANK.NS",  "av": "KOTAKBANK.BSE",  "name": "Kotak Bank"},
    {"symbol": "LT.NS",         "av": "LT.BSE",          "name": "L&T"},
    {"symbol": "AXISBANK.NS",   "av": "AXISBANK.BSE",   "name": "Axis Bank"},
    {"symbol": "ASIANPAINT.NS", "av": "ASIANPAINT.BSE", "name": "Asian Paints"},
    {"symbol": "MARUTI.NS",     "av": "MARUTI.BSE",      "name": "Maruti"},
    {"symbol": "WIPRO.NS",      "av": "WIPRO.BSE",       "name": "Wipro"},
    {"symbol": "HCLTECH.NS",    "av": "HCLTECH.BSE",    "name": "HCL Tech"},
    {"symbol": "SUNPHARMA.NS",  "av": "SUNPHARMA.BSE",  "name": "Sun Pharma"},
    {"symbol": "TITAN.NS",      "av": "TITAN.BSE",       "name": "Titan"},
    {"symbol": "BAJFINANCE.NS", "av": "BAJFINANCE.BSE", "name": "Bajaj Finance"},
    {"symbol": "NESTLEIND.NS",  "av": "NESTLEIND.BSE",  "name": "Nestle India"},
]


def safe_name(symbol):
    return symbol.replace(".", "_")


def fetch_av(av_symbol):
    """Fetch from Alpha Vantage."""
    try:
        params = {
            "function": "TIME_SERIES_DAILY",
            "symbol": av_symbol,
            "outputsize": "full",
            "apikey": AV_KEY,
        }
        resp = requests.get(BASE_URL, params=params, timeout=30)
        data = resp.json()

        if "Time Series (Daily)" not in data:
            if "Information" in data:
                print(f"   ⚠️ AV limit reached: {data['Information'][:80]}")
            return None

        ts = data["Time Series (Daily)"]
        start = datetime.strptime(START_DATE, "%Y-%m-%d")
        end   = datetime.strptime(END_DATE, "%Y-%m-%d")

        rows = []
        for date_str in sorted(ts.keys()):
            date = datetime.strptime(date_str, "%Y-%m-%d")
            if start <= date <= end:
                rows.append({
                    "Date":  date_str,
                    "Close": float(ts[date_str]["4. close"])
                })

        return rows if len(rows) >= 60 else None

    except Exception as e:
        print(f"   AV error: {e}")
        return None


def fetch_yfinance(symbol):
    """Fetch from yfinance as fallback."""
    try:
        import yfinance as yf
        ticker = yf.Ticker(symbol)
        df = ticker.history(start=START_DATE, end=END_DATE)
        if df is None or df.empty:
            return None
        rows = []
        for idx, row in df.iterrows():
            rows.append({
                "Date":  idx.strftime("%Y-%m-%d"),
                "Close": round(float(row["Close"]), 2)
            })
        return rows if len(rows) >= 60 else None
    except Exception as e:
        print(f"   yfinance error: {e}")
        return None


def main():
    print("=" * 55)
    print("  Downloading stock data — saves to data/ folder")
    print("=" * 55)

    success = []
    failed  = []

    for i, stock in enumerate(STOCKS, 1):
        symbol = stock["symbol"]
        name   = stock["name"]
        fname  = os.path.join(DATA_DIR, safe_name(symbol) + ".csv")

        print(f"\n[{i:02d}/20] {symbol} — {name}")

        # Skip if already downloaded
        if os.path.exists(fname):
            df = pd.read_csv(fname)
            print(f"   ✅ Already exists — {len(df)} rows")
            success.append(symbol)
            continue

        # Try Alpha Vantage first
        print(f"   📥 Trying Alpha Vantage...")
        rows = fetch_av(stock["av"])

        # Fallback to yfinance
        if not rows:
            print(f"   📥 Trying yfinance...")
            rows = fetch_yfinance(symbol)

        if rows:
            df = pd.DataFrame(rows)
            df.to_csv(fname, index=False)
            print(f"   ✅ Saved {len(rows)} rows → {fname}")
            success.append(symbol)
        else:
            print(f"   ❌ Failed — could not fetch data")
            failed.append(symbol)

        # Wait between requests to avoid rate limiting
        if i < len(STOCKS):
            time.sleep(13)  # AV free plan: 5 calls/min = 12s gap

    print("\n" + "=" * 55)
    print(f"  DONE: {len(success)}/20 stocks downloaded")
    if failed:
        print(f"  Failed: {failed}")
        print(f"  Run again tomorrow for failed stocks")
    print("=" * 55)


if __name__ == "__main__":
    main()
