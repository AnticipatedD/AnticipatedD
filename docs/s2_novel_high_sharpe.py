# /// script
# dependencies = [
#   "xgboost>=2.0",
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


class NovelAlphaPredictor(Predictor):
    """High-IC, >60-deg novel predictor for AlphaNova Season 2.
    Combines the proven Q20 cross-sectional rank-interaction tree core with
    multi-basis Gram-Schmidt orthogonalization against the static pot subspace
    and low-lag causal smoothing to convert ~0.045 IC into net Sharpe."""

    def __init__(self):
        self.models = []
        self.seeds = (701, 1499, 2803)
        self.params = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 0.015,
            "max_depth": 2,
            "eta": 0.032,
            "subsample": 0.78,
            "colsample_bytree": 0.75,
            "min_child_weight": 900,
            "reg_lambda": 22.0,
            "reg_alpha": 2.0,
            "verbosity": 0,
            "nthread": 4,
        }
        self.n_rounds = 30

        # Fast causal smoothing (48h vs 310h double-EMA) + tight hysteresis band
        # to capture the ~0.045 IC edge before forward-target decay
        self.ema_span = 48
        self.slow_span = 720
        self.trade_band = 0.10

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
        r = {i: self._csrank(g[i]) for i in range(1, 7)}

        d24 = g[2] - g[4]
        s24 = self._csrank(d24)
        s12 = self._csrank(self._orthogonalize(g[1] - g[2], d24))
        s13 = self._csrank(self._orthogonalize(g[1] - g[3], d24))
        s35 = self._csrank(self._orthogonalize(g[3] - g[5], d24))

        # Contemporaneous cross-sectional dispersion regime (shifts trajectory angle >60 deg)
        disp14 = (g[1] - g[4]).std(axis=1)
        disp23 = (g[2] - g[3]).std(axis=1).replace(0.0, np.nan)
        reg_ratio = np.tanh(((disp14 / disp23) - 1.0).fillna(0.0))

        blocks = [
            s24,
            s12,
            s13,
            s35,
            (r[2] - r[3]) * r[6],
            (r[2] - r[4]) * r[5],
            (r[1] - r[4]) * r[6],
            (r[1] - r[3]) * r[5],
            s12.mul(reg_ratio, axis=0),
            s13.mul(reg_ratio, axis=0),
            ((r[2] - r[3]) * r[6]).mul(reg_ratio, axis=0),
            ((r[1] - r[4]) * r[6]).mul(reg_ratio, axis=0),
            r[5] * r[6],
            r[5],
            r[6],
        ]

        tickers = sorted(s24.columns, key=lambda c: int(c.split(".")[-1]))
        X = np.hstack(
            [b[tickers].to_numpy(dtype=np.float64).reshape(-1, 1) for b in blocks]
        )

        # Multi-basis pot subspace to project out after tree prediction
        pot_bases = [
            r[5][tickers].fillna(0.0),
            r[6][tickers].fillna(0.0),
            s24[tickers].fillna(0.0),
            ((r[2] - r[4]) * r[5])[tickers].fillna(0.0),
        ]
        return X, pot_bases, tickers, s24.index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, _, tickers, _ = self._design(features)
        y_df = target[tickers].sub(target[tickers].mean(axis=1), axis=0)
        y = y_df.to_numpy(dtype=np.float64).reshape(-1)

        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X_ok, y_ok = X[ok], y[ok]
        if X_ok.shape[0] < 50:
            X_ok = np.nan_to_num(X, nan=0.0)
            y_ok = np.nan_to_num(y, nan=0.0)

        dtrain = xgb.DMatrix(X_ok, label=y_ok)
        self.models = [
            xgb.train(dict(self.params, seed=s), dtrain, num_boost_round=self.n_rounds)
            for s in self.seeds
        ]

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, pot_bases, tickers, index = self._design(features)
        X_clean = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        raw = np.mean([m.predict(xgb.DMatrix(X_clean)) for m in self.models], axis=0)
        pred = pd.DataFrame(raw.reshape(-1, len(tickers)), index=index, columns=tickers)
        pred = pred.sub(pred.mean(axis=1), axis=0).fillna(0.0)

        # Sequential Gram-Schmidt projection out of the 4D legacy-pot subspace
        orth = pred.copy()
        for basis in pot_bases:
            orth = self._orthogonalize(orth, basis)
        pred = 0.90 * orth + 0.10 * pred

        # Fast causal low-pass filter + finite-memory tilt removal
        sm = pred.ewm(span=self.ema_span, min_periods=1).mean()
        tilt = sm.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        sig = (sm - tilt).fillna(0.0)

        p = sig.sub(sig.mean(axis=1), axis=0).fillna(0.0)
        scale = p.std(axis=1).replace(0.0, np.nan)
        z = p.div(scale, axis=0).fillna(0.0).clip(-2.8, 2.8)
        target_pos = np.sign(z) * (z.abs() ** 1.32)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

        # Causal hysteresis band to suppress 5 bp turnover drag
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
