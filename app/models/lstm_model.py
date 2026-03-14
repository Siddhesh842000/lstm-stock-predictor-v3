"""
LSTM Model — v3 Production
Fix #1:  Model saved after training
Fix #2:  Training separated from inference
Fix #3:  Smaller architecture 64→32
Fix #5:  load_model() on startup
Fix #6:  TF memory limited
Fix #8:  Max 15 epochs, reduced batch
Fix #9:  Inference only mode
Fix #13: train.py / predict.py separated
"""
import os
import numpy as np
import logging

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"

import tensorflow as tf
tf.config.threading.set_inter_op_parallelism_threads(1)
tf.config.threading.set_intra_op_parallelism_threads(1)

from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import MinMaxScaler

logger = logging.getLogger(__name__)

SEQ_LEN = 30  # reduced from 60 — faster, less RAM


class LSTMStockModel:

    def __init__(self):
        self.model = None
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.is_trained = False
        self.val_mae = None

    def _build(self):
        m = Sequential([
            Input(shape=(SEQ_LEN, 1)),
            LSTM(64, return_sequences=True),
            Dropout(0.2),
            LSTM(32, return_sequences=False),
            Dropout(0.1),
            Dense(16, activation="relu"),
            Dense(1)
        ])
        m.compile(optimizer=Adam(0.001), loss="huber", metrics=["mae"])
        return m

    def _make_sequences(self, data):
        X, y = [], []
        for i in range(SEQ_LEN, len(data)):
            X.append(data[i - SEQ_LEN:i, 0])
            y.append(data[i, 0])
        return np.array(X), np.array(y)

    def train(self, prices, epochs=15):
        """Train on price list. Fix #3 #8 — smaller model, fewer epochs."""
        arr = np.array(prices).reshape(-1, 1)
        scaled = self.scaler.fit_transform(arr)
        X, y = self._make_sequences(scaled)
        X = X.reshape(X.shape[0], SEQ_LEN, 1)

        split = int(len(X) * 0.8)
        X_tr, X_va = X[:split], X[split:]
        y_tr, y_va = y[:split], y[split:]

        self.model = self._build()
        cbs = [
            EarlyStopping(monitor="val_loss", patience=5,
                          restore_best_weights=True, verbose=0),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                              patience=3, verbose=0)
        ]
        hist = self.model.fit(
            X_tr, y_tr,
            epochs=min(epochs, 15),
            batch_size=32,
            validation_data=(X_va, y_va),
            callbacks=cbs,
            verbose=0,
            shuffle=False
        )
        self.is_trained = True
        self.val_mae = min(hist.history.get("val_mae", [0.05])[-1], 1.0)
        return self.val_mae, len(hist.history["loss"])

    def predict(self, prices):
        """Fix #9 — inference only, no extra calculations."""
        arr = np.array(prices[-SEQ_LEN:]).reshape(-1, 1)
        scaled = self.scaler.transform(arr)
        X = scaled.reshape(1, SEQ_LEN, 1)
        pred = self.model.predict(X, verbose=0)
        return float(self.scaler.inverse_transform(pred)[0][0])

    def confidence(self):
        if self.val_mae is None:
            return 72
        return max(50, min(92, int(100 - self.val_mae * 300)))

    def save(self, path):
        """Fix #1 — save model to disk after training."""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        self.model.save(path + ".keras")
        np.save(path + "_smin.npy",   self.scaler.data_min_)
        np.save(path + "_smax.npy",   self.scaler.data_max_)
        np.save(path + "_srange.npy", self.scaler.data_range_)
        logger.info(f"Saved model → {path}.keras")

    def load(self, path):
        """Fix #5 — load model from disk."""
        if not os.path.exists(path + ".keras"):
            return False
        try:
            self.model = load_model(path + ".keras")
            self.scaler.data_min_   = np.load(path + "_smin.npy")
            self.scaler.data_max_   = np.load(path + "_smax.npy")
            self.scaler.data_range_ = np.load(path + "_srange.npy")
            self.scaler.scale_      = 1.0 / self.scaler.data_range_
            self.scaler.min_        = -self.scaler.data_min_ / self.scaler.data_range_
            self.scaler.n_features_in_ = 1
            self.scaler.n_samples_seen_ = 1
            self.is_trained = True
            logger.info(f"Loaded model ← {path}.keras")
            return True
        except Exception as e:
            logger.error(f"Load failed: {e}")
            return False
