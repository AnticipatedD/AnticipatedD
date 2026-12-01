# /// script
# dependencies = [
#   "catboost>=1.2",
#   "numpy",
#   "pandas",
# ]
# ///

import warnings
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from predictor import Predictor

warnings.filterwarnings("ignore")


class MyPredictor(Predictor):
    def __init__(self):
        self.models = []
        self.seeds = (101, 307, 601)
        self.cb_params = {
            "loss_function": "RMSE",
            "iterations": 45,
            "depth": 2,
            "learning_rate": 0.04,
            "l2_leaf_reg": 25.0,
            "subsample": 0.75,
            "rsm": 0.75,
            "random_strength": 1.5,
            "thread_count": 4,
            "verbose": 0,
        }
        # Finite-lookback causal filters (invariant to prefix padding)
        self.ema1_span = 140
        self.ema2_span = 90
        self.slow_span = 1500
        self.trade_band = 0.018

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).values.reshape(-1, 1)
        return ((r - 0.5 * (n + 1.0)) / (0.5 * np.maximum(n - 1.0, 1.0))).fillna(0.0)

    def _blocks(self, features: pd.DataFrame) -> dict[str, pd.DataFrame]:
        # 100% contemporaneous rank basis
        r1 = self._csrank(features["Feature.1"])
        r2 = self._csrank(features["Feature.2"])
        r3 = self._csrank(features["Feature.3"])
        r4 = self._csrank(features["Feature.4"])
        r5 = self._csrank(features["Feature.5"])
        r6 = self._csrank(features["Feature.6"])

        b = {
            "b1": r1,
            "b2": r2,
            "b3": r3,
            "b4": r4,
            "b5": r5,
            "b6": r6,
            "b7": self._csrank(r1 + r5),
            "b8": self._csrank(r2 + r6),
            "b9": self._csrank(r3 + r6),
            "b10": self._csrank(r4 + r5),
            "b11": self._csrank(r1 - r3),
            "b12": self._csrank(r2 - r4),
            "b13": self._csrank((r1 + r2 + r6) - (r3 + r4 + r5)),
        }
        return b

    def _design(self, features: pd.DataFrame):
        b = self._blocks(features)
        tickers = list(b["b1"].columns)
        X = np.hstack([b[k][tickers].values.reshape(-1, 1) for k in b])
        return X, tickers, b["b1"].index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._design(features)
        y = target[tickers].values.reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X_ok = np.nan_to_num(X[ok], nan=0.0)
        y_ok = y[ok]

        self.models = []
        for s in self.seeds:
            cb = CatBoostRegressor(**dict(self.cb_params, random_seed=s))
            cb.fit(X_ok, y_ok)
            self.models.append(cb)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        assert len(self.models) > 0, "Must call train() before predict()"
        X, tickers, index = self._design(features)
        X_clean = np.nan_to_num(X, nan=0.0)

        raw = np.mean([m.predict(X_clean) for m in self.models], axis=0)
        pred = pd.DataFrame(raw.reshape(-1, len(tickers)), index=index, columns=tickers)

        # Two-stage finite-lookback causal low-pass filter + lagged slow baseline removal
        lp1 = pred.ewm(span=self.ema1_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.ema2_span, min_periods=1).mean()
        slow = lp2.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        signal = (lp2 - slow).fillna(0.0)

        # Cross-sectional demean + unit L1 leverage scaling (keeps fee drag low)
        p = signal.sub(signal.mean(axis=1), axis=0).fillna(0.0)
        l1 = p.abs().sum(axis=1).replace(0.0, np.nan)
        target_pos = p.div(l1, axis=0).fillna(0.0)

        # Causal row-by-row hysteresis no-trade band (1D initial row vector)
        arr = np.asarray(target_pos.values, dtype=np.float64)
        n_rows, _ = arr.shape
        held = arr.copy()
        if n_rows > 1:
            curr = arr[0].copy()
            band = self.trade_band
            for t in range(1, n_rows):
                diff = arr[t] - curr
                move = np.sign(diff) * np.maximum(np.abs(diff) - band, 0.0)
                curr = curr + move
                held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0)
