"""
train_all.py — Run ONCE on your PC
====================================
Fix #2:  Training separated from API
Fix #7:  Pre-trained models included in Docker
Fix #13: Training code separated

This script:
1. Downloads 3 years of data for all 20 NSE stocks
2. Trains LSTM model for each stock
3. Saves .keras files to pretrained_models/ folder
4. Docker image includes these files
5. EC2 NEVER trains — only predicts

Usage:
    python train_all.py

Time: ~15-20 minutes on PC (one time only)
"""

import os
import sys
import time
import yfinance as yf
import numpy as np

# Add project to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.models.lstm_model import LSTMStockModel

# Output directory — included in Docker image
MODELS_DIR = "pretrained_models"
os.makedirs(MODELS_DIR, exist_ok=True)

# All 20 NSE stocks
STOCKS = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "HINDUNILVR.NS", "SBIN.NS", "BHARTIARTL.NS", "ITC.NS", "KOTAKBANK.NS",
    "LT.NS", "AXISBANK.NS", "ASIANPAINT.NS", "MARUTI.NS", "WIPRO.NS",
    "HCLTECH.NS", "SUNPHARMA.NS", "TITAN.NS", "BAJFINANCE.NS", "NESTLEIND.NS"
]

# Train on last 3 years
END_DATE   = "2024-12-31"
START_DATE = "2022-01-01"


def fetch_prices(symbol):
    """Fetch closing prices using most reliable method."""
    try:
        ticker = yf.Ticker(symbol)
        df = ticker.history(start=START_DATE, end=END_DATE)
        if df is not None and not df.empty and "Close" in df.columns:
            prices = [float(p) for p in df["Close"].dropna() if p > 0]
            if len(prices) >= 60:
                return prices
    except Exception as e:
        print(f"   Method 1 failed: {e}")

    try:
        import yfinance as yf2
        df = yf2.download(symbol, start=START_DATE, end=END_DATE,
                          progress=False, auto_adjust=True, multi_level_index=False)
        if df is not None and not df.empty:
            col = "Close" if "Close" in df.columns else df.columns[0]
            prices = [float(p) for p in df[col].dropna() if p > 0]
            if len(prices) >= 60:
                return prices
    except Exception as e:
        print(f"   Method 2 failed: {e}")

    return None


def safe_symbol(symbol):
    return symbol.replace(".", "_").replace("/", "_")


def main():
    print("=" * 60)
    print("  LSTM Stock Predictor — Pre-Training Script")
    print("  This runs ONCE on your PC. EC2 will never train.")
    print("=" * 60)
    print(f"\n  Training {len(STOCKS)} stocks from {START_DATE} to {END_DATE}")
    print(f"  Models saved to: {MODELS_DIR}/\n")

    success = []
    failed  = []

    for i, symbol in enumerate(STOCKS, 1):
        print(f"[{i:02d}/{len(STOCKS)}] {symbol}")

        model_path = os.path.join(MODELS_DIR, safe_symbol(symbol))

        # Skip if already trained
        if os.path.exists(model_path + ".keras"):
            print(f"        ✅ Already trained — skipping")
            success.append(symbol)
            continue

        # Fetch data
        print(f"        📥 Downloading data...")
        prices = fetch_prices(symbol)

        if prices is None:
            print(f"        ❌ FAILED — could not fetch data")
            failed.append(symbol)
            continue

        print(f"        📊 {len(prices)} data points fetched")

        # Train
        print(f"        🤖 Training LSTM...")
        t0 = time.time()
        try:
            model = LSTMStockModel()
            val_mae, epochs = model.train(prices, epochs=15)
            elapsed = time.time() - t0

            # Save
            model.save(model_path)
            conf = model.confidence()
            print(f"        ✅ Done in {elapsed:.0f}s | epochs={epochs} | confidence={conf}%")
            success.append(symbol)

        except Exception as e:
            print(f"        ❌ Training failed: {e}")
            failed.append(symbol)

        # Small pause between stocks
        time.sleep(1)

    # Summary
    print("\n" + "=" * 60)
    print(f"  COMPLETE: {len(success)}/{len(STOCKS)} models trained")
    if success:
        print(f"\n  ✅ Success ({len(success)}):")
        for s in success:
            print(f"     {s}")
    if failed:
        print(f"\n  ❌ Failed ({len(failed)}):")
        for s in failed:
            print(f"     {s}")
    print("\n  Next step: build Docker image")
    print("  docker build -t lstm-stock-predictor .")
    print("=" * 60)


if __name__ == "__main__":
    main()
