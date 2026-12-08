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

class CatBoostButterflyTailPredictor(Predictor):
    def __init__(self):
        self.models = []
        self.seeds = (23, 71, 137, 193)
        self.cb_params = {
            "loss_function": "Huber:delta=0.016",
            "iterations": 48,
            "depth": 3,
            "learning_rate": 0.032,
            "l2_leaf_reg": 28.0,
            "subsample": 0.75,
            "rsm": 0.75,
            "random_strength": 1.2,
            "thread_count": 4,
            "verbose": 0,
        }
        self.fast_span = 96
        self.mid_span = 280
        self.long_span = 840
        self.slow_span = 2400
        self.trade_band = 0.34

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).to_numpy(dtype=np.float64).reshape(-1, 1)
        denom = 0.5 * np.maximum(n - 1.0, 1.0)
        return ((r - 0.5 * (n + 1.0)) / denom).fillna(0.0)

    @staticmethod
    def _robust_tanh(df: pd.DataFrame) -> pd.DataFrame:
        med = df.median(axis=1)
        mad = (df.sub(med, axis=0)).abs().median(axis=1)
        scale = 1.4826 * mad
        safe_scale = scale.where(scale > 1e-12, 1.0)
        z = df.sub(med, axis=0).div(safe_scale, axis=0).where(scale > 1e-12, 0.0)
        return np.tanh(0.65 * z).fillna(0.0)

    def _design(self, features: pd.DataFrame):
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}
        t = {i: self._robust_tanh(g[i]) for i in range(1, 7)}

        # Butterfly curvature spreads + signed quadratic outlier tails
        bfly_235 = self._csrank(g[2] + g[5] - 2.0 * g[3])
        bfly_145 = self._csrank(g[1] + g[4] - 2.0 * g[5])
        bfly_246 = self._csrank(g[2] + g[6] - 2.0 * g[4])

        tail_3 = np.sign(r[3]) * (r[3] ** 2)
        tail_4 = np.sign(r[4]) * (r[4] ** 2)
        tail_5 = np.sign(r[5]) * (r[5] ** 2)
        tail_6 = np.sign(r[6]) * (r[6] ** 2)

        blocks = [
            bfly_235,
            bfly_145,
            bfly_246,
            tail_3,
            tail_4,
            tail_5,
            tail_6,
            r[3] * r[4],
            r[4] * r[5],
            r[1] * r[4],
            (t[3] - t[4]) * t[5],
            (t[2] - t[5]) * t[6],
        ]

        tickers = list(r[1].columns)
        X = np.hstack(
            [b[tickers].to_numpy(dtype=np.float64).reshape(-1, 1) for b in blocks]
        )
        return X, tickers, r[1].index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._design(features)
        y = target[tickers].clip(-3.5, 3.5).to_numpy(dtype=np.float64).reshape(-1)

        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        if np.sum(ok) < 500:
            self.models = []
            return

        X_tr = np.asarray(X[ok], dtype=np.float64)
        y_tr = np.asarray(y[ok], dtype=np.float64)

        self.models = []
        for s in self.seeds:
            cb = CatBoostRegressor(**dict(self.cb_params, random_seed=s))
            cb.fit(X_tr, y_tr)
            self.models.append(cb)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, tickers, index = self._design(features)
        if not self.models:
            return pd.DataFrame(0.0, index=index, columns=tickers, dtype=np.float64)

        X_clean = np.asarray(np.nan_to_num(X, nan=0.0), dtype=np.float64)
        raw = np.mean([m.predict(X_clean) for m in self.models], axis=0)

        pred = pd.DataFrame(raw.reshape(-1, len(tickers)), index=index, columns=tickers)
        pred = pred.sub(pred.mean(axis=1), axis=0).fillna(0.0)

        # Three-horizon causal EWMA blend (reduces IC Std while retaining dispersion sensitivity)
        e_fast = pred.ewm(span=self.fast_span, min_periods=1).mean()
        e_mid = pred.ewm(span=self.mid_span, min_periods=1).mean()
        e_long = pred.ewm(span=self.long_span, min_periods=1).mean()
        blended = 0.25 * e_fast + 0.45 * e_mid + 0.30 * e_long

        tilt = blended.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        sig = (blended - tilt).fillna(0.0)

        p = sig.sub(sig.mean(axis=1), axis=0).fillna(0.0)
        sd = p.std(axis=1)
        safe_sd = sd.where(sd > 1e-12, 1.0)
        z = p.div(safe_sd, axis=0).where(sd > 1e-12, 0.0).clip(-3.0, 3.0)
        target_pos = np.sign(z) * (z.abs() ** 1.35)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

        arr = np.asarray(target_pos.values, dtype=np.float64)
        held = arr.copy()
        if len(arr) > 1:
            curr = arr[0].copy()
            band = self.trade_band
            for t in range(1, len(arr)):
                diff = arr[t] - curr
                curr = curr + np.sign(diff) * np.maximum(np.abs(diff) - band, 0.0)
                held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0)
