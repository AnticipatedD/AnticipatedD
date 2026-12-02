# /// script
# dependencies = [
#   "lightgbm>=4.0",
#   "numpy",
#   "pandas",
# ]
# ///

import gc
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from predictor import Predictor

warnings.filterwarnings("ignore")


class AsymmetricCopulaLGBPredictor(Predictor):
    def __init__(self):
        self.models = []
        self.seeds = (23, 67, 113, 179)
        self.params = {
            "objective": "huber",
            "alpha": 0.015,
            "boosting_type": "gbdt",
            "extra_trees": False,
            "num_leaves": 5,
            "max_depth": 2,
            "learning_rate": 0.032,
            "subsample": 0.78,
            "subsample_freq": 1,
            "colsample_bytree": 0.72,
            "min_child_samples": 900,
            "reg_alpha": 2.0,
            "reg_lambda": 24.0,
            "n_estimators": 44,
            "n_jobs": 4,
            "verbose": -1,
        }
        self.smooth_span = 92
        self.slow_span = 960
        self.trade_band = 0.21

    @staticmethod
    def _robust_tanh(df: pd.DataFrame) -> pd.DataFrame:
        med = df.median(axis=1)
        diff = df.sub(med, axis=0)
        mad = diff.abs().median(axis=1)
        scale = 1.4826 * mad
        safe_scale = scale.where(scale > 1e-12, 1.0)
        z = diff.div(safe_scale, axis=0).where(scale > 1e-12, 0.0)
        return np.tanh(0.70 * z).fillna(0.0)

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).to_numpy(dtype=np.float64).reshape(-1, 1)
        denom = 0.5 * np.maximum(n - 1.0, 1.0)
        return ((r - 0.5 * (n + 1.0)) / denom).fillna(0.0)

    @staticmethod
    def _orthogonalize(target_df: pd.DataFrame, basis_df: pd.DataFrame) -> pd.DataFrame:
        t_c = target_df.sub(target_df.mean(axis=1), axis=0).fillna(0.0)
        b_c = basis_df.sub(basis_df.mean(axis=1), axis=0).fillna(0.0)
        num = (t_c * b_c).sum(axis=1)
        den = (b_c * b_c).sum(axis=1)
        beta = np.where(den > 1e-12, num / np.where(den > 1e-12, den, 1.0), 0.0)
        return t_c.sub(b_c.mul(beta, axis=0), axis=0)

    def _design(self, features: pd.DataFrame):
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        t = {i: self._robust_tanh(g[i]) for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}

        energy = (t[1].abs() + t[3].abs() + t[4].abs()) / 3.0
        rat_24 = self._csrank((t[2] - t[4]) / (0.5 + energy))
        rat_31 = self._csrank((t[3] - t[1]) / (0.5 + energy))
        rat_42 = self._csrank((t[4] - t[2]) / (0.5 + energy))

        geom_246 = np.sign(t[2] - t[4]) * np.sqrt((t[2] - t[4]).abs() * r[6].abs())
        geom_315 = np.sign(t[3] - t[1]) * np.sqrt((t[3] - t[1]).abs() * r[5].abs())
        geom_145 = np.sign(t[1] - t[4]) * np.sqrt((t[1] - t[4]).abs() * r[5].abs())

        orth_56 = self._csrank(self._orthogonalize(t[5] * t[6], t[6]))
        orth_diff = self._csrank(self._orthogonalize(r[6] - r[5], t[6]))

        blocks = [
            rat_24,
            rat_31,
            rat_42,
            geom_246,
            geom_315,
            geom_145,
            orth_56,
            orth_diff,
            t[2] * t[6],
            t[3] * t[5],
        ]

        tickers = list(rat_24.columns)
        X = np.hstack([b[tickers].to_numpy(dtype=np.float32).reshape(-1, 1) for b in blocks])
        return X, tickers, rat_24.index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._design(features)
        y = target[tickers].to_numpy(dtype=np.float32).reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X_ok, y_ok = X[ok], y[ok]

        if len(y_ok) < 100:
            self.models = []
            return

        self.models = []
        for s in self.seeds:
            p = dict(self.params, random_state=s)
            est = lgb.LGBMRegressor(**p)
            est.fit(X_ok, y_ok)
            self.models.append(est)

        del X, y, X_ok, y_ok
        gc.collect()

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, tickers, index = self._design(features)
        if not self.models:
            return pd.DataFrame(0.0, index=index, columns=tickers, dtype=np.float64)

        X_clean = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        raw = np.mean([m.predict(X_clean) for m in self.models], axis=0)
        pred = pd.DataFrame(raw.reshape(-1, len(tickers)), index=index, columns=tickers)
        pred = pred.sub(pred.mean(axis=1), axis=0).fillna(0.0)

        sm = pred.ewm(span=self.smooth_span, min_periods=1).mean()
        tilt = sm.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        signal = (sm - tilt).fillna(0.0)

        p = signal.sub(signal.mean(axis=1), axis=0).fillna(0.0)
        std = p.std(axis=1)
        safe_std = std.where(std > 1e-12, 1.0)
        z = p.div(safe_std, axis=0).where(std > 1e-12, 0.0).clip(-2.8, 2.8)
        target_pos = np.sign(z) * (z.abs() ** 1.15)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

        arr = np.asarray(target_pos.values, dtype=np.float64)
        n_rows, _ = arr.shape
        held = np.zeros_like(arr)
        if n_rows > 0:
            curr = arr[0].copy()
            held[0] = curr
            band = self.trade_band
            for t in range(1, n_rows):
                diff = arr[t] - curr
                move = np.sign(diff) * np.maximum(np.abs(diff) - band, 0.0)
                curr = curr + move
                held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0)
