"""
Flask App v3
Fix #11: Model warmup on startup
Fix #15: Proper error messages exposed to frontend
"""
import logging
import os
from flask import Flask, jsonify, request, render_template
from flask_cors import CORS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)


def create_app():
    app = Flask(__name__)
    CORS(app)

    # Fix #11 — warmup models at startup
    with app.app_context():
        try:
            from app.services.prediction_service import warmup
            warmup()
        except Exception as e:
            logger.warning(f"Warmup failed: {e}")

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/health")
    def health():
        return jsonify({"status": "ok", "service": "Stock Price Prediction System", "version": "3.0"})

    @app.route("/api/symbols")
    def symbols():
        from app.services.stock_service import StockDataService
        return jsonify({"symbols": StockDataService.get_symbols()})

    @app.route("/predict", methods=["POST"])
    def predict():
        try:
            data = request.get_json()
            if not data:
                return jsonify({"error": "Request body must be JSON."}), 400

            symbol     = data.get("stock_symbol", "").upper().strip()
            start_date = data.get("start_date", "").strip()
            end_date   = data.get("end_date", "").strip()

            from app.services.prediction_service import run_prediction
            result = run_prediction(symbol, start_date, end_date)
            return jsonify(result)

        except ValueError as e:
            logger.warning(f"Validation: {e}")
            return jsonify({"error": str(e)}), 400
        except Exception as e:
            logger.error(f"Prediction error: {e}", exc_info=True)
            # Fix #15 — expose real error to frontend
            return jsonify({"error": f"Prediction failed: {str(e)}"}), 500

    return app
