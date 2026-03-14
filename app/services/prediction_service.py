"""
Prediction Service v3
Fix #2:  No training in API — loads pre-trained models only
Fix #5:  Model loaded at startup from pretrained_models/
Fix #7:  Pre-trained files inside Docker image
Fix #9:  Inference only
Fix #11: Model warmup on startup
Fix #12: Low RAM usage — no training = 400MB only
Fix #13: Separated from training code
"""
import os
import logging
from datetime import datetime, timedelta

from app.models.lstm_model import LSTMStockModel
from app.services.stock_service import StockDataService

logger = logging.getLogger(__name__)

# Fix #7 — pretrained models inside Docker image at this path
PRETRAINED_DIR = os.path.join(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))), "pretrained_models")

# Fallback: persistent volume on EC2
CACHE_DIR = os.environ.get("MODEL_CACHE_DIR", "/app/model_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

# In-memory model cache Fix #5
_models = {}


def safe_sym(symbol):
    return symbol.replace(".", "_").replace("/", "_")


def _load_model(symbol):
    """
    Load model — checks 2 locations:
    1. pretrained_models/ (inside Docker image — preferred)
    2. /app/model_cache/ (EC2 persistent volume — fallback)
    NEVER trains on EC2.
    """
    if symbol in _models:
        return _models[symbol], True

    key = safe_sym(symbol)
    model = LSTMStockModel()

    # Check pretrained models first (inside Docker)
    path1 = os.path.join(PRETRAINED_DIR, key)
    if model.load(path1):
        _models[symbol] = model
        logger.info(f"Loaded pretrained model for {symbol}")
        return model, True

    # Check cache dir (EC2 volume)
    path2 = os.path.join(CACHE_DIR, key)
    if model.load(path2):
        _models[symbol] = model
        logger.info(f"Loaded cached model for {symbol}")
        return model, True

    logger.warning(f"No pretrained model for {symbol}")
    return None, False


def warmup():
    """Fix #11 — warmup: load all pretrained models at startup."""
    if not os.path.exists(PRETRAINED_DIR):
        logger.warning(f"pretrained_models/ not found at {PRETRAINED_DIR}")
        return
    loaded = 0
    for f in os.listdir(PRETRAINED_DIR):
        if f.endswith(".keras"):
            symbol = f.replace(".keras", "").replace("_NS", ".NS").replace("_", ".")
            # Best effort warmup
            try:
                model = LSTMStockModel()
                path = os.path.join(PRETRAINED_DIR, f.replace(".keras", ""))
                if model.load(path):
                    sym_key = f.replace(".keras", "").replace("_", ".")
                    _models[sym_key] = model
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
        e = datetime.strptime(end_date, "%Y-%m-%d")
    except ValueError:
        raise ValueError("Dates must be YYYY-MM-DD format.")
    if s >= e:
        raise ValueError("start_date must be before end_date.")
    if (e - s).days < 180:
        raise ValueError(f"Date range must be at least 6 months. Got {(e-s).days} days.")
    if e > datetime.now():
        raise ValueError("end_date cannot be in the future.")


def run_prediction(symbol, start_date, end_date):
    validate(symbol, start_date, end_date)

    # Fix #14 — fetch with caching
    historical    = StockDataService.fetch_historical(symbol, start_date, end_date)
    dates         = [d for d, _ in historical]
    prices        = [p for _, p in historical]
    current_price = prices[-1]

    # Fix #2 — load model, never train
    model, found = _load_model(symbol)
    if not found or model is None:
        raise ValueError(
            f"No pre-trained model found for {symbol}. "
            "Please run train_all.py on your PC first, "
            "then rebuild the Docker image."
        )

    # Fix #9 — inference only
    predicted_price = model.predict(prices)
    change_pct = ((predicted_price - current_price) / current_price) * 100

    if change_pct > 0.1:
        signal = "BUY"
    elif change_pct < -0.1:
        signal = "SELL"
    else:
        signal = "HOLD"

    confidence = model.confidence()

    # Subsample chart (max 300 points)
    max_pts = 300
    if len(dates) > max_pts:
        step = len(dates) // max_pts
        cdates  = dates[::step]
        cprices = prices[::step]
    else:
        cdates  = dates
        cprices = prices

    # Next trading day
    last = datetime.strptime(dates[-1], "%Y-%m-%d")
    nxt  = last + timedelta(days=1)
    while nxt.weekday() >= 5:
        nxt += timedelta(days=1)

    return {
        "current_price":   round(current_price, 2),
        "predicted_price": round(predicted_price, 2),
        "expected_change": f"{change_pct:+.2f}%",
        "prediction":      signal,
        "confidence":      f"{confidence}%",
        "from_cache":      True,
        "chart": {
            "dates":           cdates,
            "prices":          [round(p, 2) for p in cprices],
            "predicted_date":  nxt.strftime("%Y-%m-%d"),
            "predicted_price": round(predicted_price, 2)
        },
        "meta": {
            "symbol":      symbol,
            "data_points": len(prices),
            "epochs_run":  0,
            "from_cache":  True,
            "mode":        "inference_only"
        }
    }
