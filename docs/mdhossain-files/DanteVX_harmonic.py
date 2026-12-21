# /// script
# dependencies = [
#   "xgboost>=2.0.0",
#   "numpy",
#   "pandas",
# ]
# ///

import warnings
import numpy as np
import pandas as pd
import xgboost as xgb
from predictor import Predictor

warnings.filterwarnings("ignore")


class MyPredictor(Predictor):
    def __init__(self):
        self.models = []
        self.seeds = (17, 53, 109)
        self.params = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 0.015,
            "max_depth": 2,
            "eta": 0.035,
            "subsample": 0.78,
            "colsample_bytree": 0.75,
            "min_child_weight": 900,
            "reg_lambda": 22.0,
            "reg_alpha": 2.0,
            "verbosity": 0,
            "nthread": 4,
        }
        self.n_rounds = 28

        # Two-stage EMA smoothing & no-trade hysteresis band
        self.ema_fast_span = 60
        self.ema_slow_span = 160
        self.trade_band = 0.35

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).to_numpy()[:, None]
        return ((r - 0.5 * (n + 1.0)) / (0.5 * np.maximum(n - 1.0, 1.0))).fillna(0.0)

    @staticmethod
    def _robust_tanh(df: pd.DataFrame) -> pd.DataFrame:
        med = df.median(axis=1)
        mad = (df.sub(med, axis=0)).abs().median(axis=1).replace(0.0, np.nan)
        z = df.sub(med, axis=0).div(1.4826 * mad, axis=0).fillna(0.0)
        return np.tanh(0.69 * z)

    @staticmethod
    def _apply_hysteresis(signal: np.ndarray, band: float) -> np.ndarray:
        """Hold previous position unless signal moves outside +/- band."""
        n_rows, n_cols = signal.shape
        out = np.zeros_like(signal, dtype=np.float64)
        curr = np.zeros(n_cols, dtype=np.float64)

        for t in range(n_rows):
            target = signal[t]
            diff = target - curr
            move = np.abs(diff) > band
            curr = np.where(move, target - np.sign(diff) * (0.5 * band), curr)
            out[t] = curr

        return out

    def _design(self, features: pd.DataFrame):
        orig_cols = list(features["Feature.1"].columns)
        cols = sorted(orig_cols, key=lambda c: int(c.split(".")[-1]))
        index = features["Feature.1"].index

        if len(index) == 0 or len(cols) == 0:
            return None, cols, orig_cols, index

        g = {i: features[f"Feature.{i}"][cols] for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}
        t = {i: self._robust_tanh(g[i]) for i in range(1, 7)}

        energy = (t[1].abs() + t[3].abs() + t[4].abs()) / 3.0
        rat_24 = self._csrank((t[2] - t[4]) / (0.5 + energy))
        rat_31 = self._csrank((t[3] - t[1]) / (0.5 + energy))
        rat_42 = self._csrank((t[4] - t[2]) / (0.5 + energy))

        s24 = self._csrank(g[2] - g[4])
        s12 = self._csrank(g[1] - g[2])

        r_stack = np.stack([r[i].to_numpy(dtype=np.float64) for i in range(1, 7)], axis=0)
        cs_std = self._csrank(pd.DataFrame(r_stack.std(axis=0), index=index, columns=cols))

        blocks = [
            rat_24,
            rat_31,
            rat_42,
            s24,
            s12,
            cs_std,
            (r[2] - r[3]) * r[6],
            (r[2] - r[4]) * r[5],
            t[5] * t[6],
            t[2] * t[6],
            r[6] - r[5],
            t[6],
        ]

        X = np.hstack([b[cols].to_numpy(dtype=np.float64).reshape(-1, 1) for b in blocks])
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        return X, cols, orig_cols, index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, cols, _, index = self._design(features)
        if X is None or len(index) < 25:
            return

        y = target[cols].to_numpy(dtype=np.float64).reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        if int(ok.sum()) < 50:
            return

        dtrain = xgb.DMatrix(X[ok], label=y[ok])
        self.models = [
            xgb.train(dict(self.params, seed=s), dtrain, num_boost_round=self.n_rounds)
            for s in self.seeds
        ]

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, cols, orig_cols, index = self._design(features)
        if X is None or len(self.models) == 0:
            return pd.DataFrame(0.0, index=index, columns=orig_cols, dtype=np.float32)

        dtest = xgb.DMatrix(X)
        raw = np.mean([m.predict(dtest) for m in self.models], axis=0)

        pred = pd.DataFrame(
            raw.reshape(-1, len(cols)),
            index=index,
            columns=cols,
            dtype=np.float32,
        )

        # Two-stage EMA filter
        ema1 = pred.ewm(span=self.ema_fast_span, min_periods=1).mean()
        ema2 = ema1.ewm(span=self.ema_slow_span, min_periods=1).mean()

        # Causal drift removal & cross-sectional demeaning
        expanding_mean = ema2.shift(1).expanding(min_periods=1).mean()
        sig = (ema2 - expanding_mean).fillna(0.0)
        sig = sig.sub(sig.mean(axis=1), axis=0).fillna(0.0)

        # Normalize cross-sectionally so trade_band operates on a consistent scale
        cs_scale = sig.std(axis=1).replace(0.0, np.nan)
        z_sig = sig.div(cs_scale, axis=0).clip(-3.0, 3.0).fillna(0.0)

        # Apply no-trade hysteresis band & re-demean cross-sectionally
        gated = self._apply_hysteresis(z_sig.to_numpy(dtype=np.float64), self.trade_band)
        out = pd.DataFrame(gated, index=index, columns=cols, dtype=np.float64)
        out = out.sub(out.mean(axis=1), axis=0).fillna(0.0)

        return out[orig_cols]
