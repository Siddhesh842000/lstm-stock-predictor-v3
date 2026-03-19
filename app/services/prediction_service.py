"""
Prediction Service v3
- Loads pre-trained models
- Uses FULL CSV data for prediction accuracy
- Shows only selected date range on chart
- Predicts next day after user's end date
"""
import os
import logging
from datetime import datetime, timedelta

from app.models.lstm_model import LSTMStockModel
from app.services.stock_service import StockDataService

logger = logging.getLogger(__name__)

PRETRAINED_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "pretrained_models"
)

_models = {}


def safe_sym(symbol):
    return symbol.replace(".", "_").replace("/", "_")


def _load_model(symbol):
    if symbol in _models:
        return _models[symbol], True

    model = LSTMStockModel()
    path  = os.path.join(PRETRAINED_DIR, safe_sym(symbol))

    if model.load(path):
        _models[symbol] = model
        logger.info(f"Loaded model for {symbol}")
        return model, True

    return None, False


def warmup():
    """Load all models at startup."""
    if not os.path.exists(PRETRAINED_DIR):
        return
    loaded = 0
    for f in os.listdir(PRETRAINED_DIR):
        if f.endswith(".keras"):
            try:
                sym_key = f.replace(".keras", "")
                model   = LSTMStockModel()
                path    = os.path.join(PRETRAINED_DIR, sym_key)
                if model.load(path):
                    # Convert back to .NS format
                    sym = sym_key.replace("_NS", ".NS")
                    _models[sym] = model
                    loaded += 1
            except Exception:
                pass
    logger.info(f"Warmup complete: {loaded} models loaded")


def validate(symbol, start_date, end_date):
    if not symbol:
        raise ValueError("stock_symbol is required.")
    if not start_date or not end_date:
        raise ValueError("start_date and end_date are required.")
    try:
        s = datetime.strptime(start_date, "%Y-%m-%d")
        e = datetime.strptime(end_date,   "%Y-%m-%d")
    except ValueError:
        raise ValueError("Dates must be YYYY-MM-DD format.")
    if s >= e:
        raise ValueError("start_date must be before end_date.")
    if e > datetime.now():
        raise ValueError("end_date cannot be in the future.")


def run_prediction(symbol, start_date, end_date):
    validate(symbol, start_date, end_date)

    # Load pre-trained model
    model, found = _load_model(symbol)
    if not found:
        raise ValueError(
            f"No pre-trained model found for {symbol}. "
            "Please run train_all.py first."
        )

    # ── Load FULL CSV data for accurate prediction ──────────
    # Always use full dataset regardless of user date range
    # This ensures LSTM has enough history to predict accurately
    full_data   = StockDataService.fetch_historical(symbol, "2022-01-01", "2024-12-31")
    full_dates  = [d for d, _ in full_data]
    full_prices = [p for _, p in full_data]

    # ── Filter chart data to user selected range ─────────────
    start_dt = datetime.strptime(start_date, "%Y-%m-%d")
    end_dt   = datetime.strptime(end_date,   "%Y-%m-%d")

    chart_data = [
        (d, p) for d, p in full_data
        if start_dt <= datetime.strptime(d, "%Y-%m-%d") <= end_dt
    ]

    # If no data in selected range — use full data for chart too
    if len(chart_data) < 2:
        chart_data = full_data

    chart_dates  = [d for d, _ in chart_data]
    chart_prices = [p for _, p in chart_data]

    # ── Current price = last price in user selected range ────
    # Find last available price on or before end_date
    end_prices = [
        p for d, p in full_data
        if datetime.strptime(d, "%Y-%m-%d") <= end_dt
    ]
    current_price = end_prices[-1] if end_prices else full_prices[-1]

    # ── Predict using FULL data ──────────────────────────────
    predicted_price = model.predict(full_prices)
    change_pct = ((predicted_price - current_price) / current_price) * 100

    if change_pct > 0.1:
        signal = "BUY"
    elif change_pct < -0.1:
        signal = "SELL"
    else:
        signal = "HOLD"

    confidence = model.confidence()

    # ── Next trading day after END DATE ──────────────────────
    # This is what user cares about — next day after their end date
    last_date = end_dt
    next_day  = last_date + timedelta(days=1)
    while next_day.weekday() >= 5:  # Skip weekends
        next_day += timedelta(days=1)
    predicted_date = next_day.strftime("%Y-%m-%d")

    # ── Subsample chart if too many points ───────────────────
    max_pts = 300
    if len(chart_dates) > max_pts:
        step         = len(chart_dates) // max_pts
        chart_dates  = chart_dates[::step]
        chart_prices = chart_prices[::step]

    return {
        "current_price":   round(current_price, 2),
        "predicted_price": round(predicted_price, 2),
        "expected_change": f"{change_pct:+.2f}%",
        "prediction":      signal,
        "confidence":      f"{confidence}%",
        "from_cache":      True,
        "chart": {
            "dates":           chart_dates,
            "prices":          [round(p, 2) for p in chart_prices],
            "predicted_date":  predicted_date,
            "predicted_price": round(predicted_price, 2)
        },
        "meta": {
            "symbol":      symbol,
            "data_points": len(full_prices),
            "chart_points": len(chart_dates),
            "epochs_run":  0,
            "from_cache":  True,
            "mode":        "inference_only"
        }
    }
