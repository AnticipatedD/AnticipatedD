# /// script
# dependencies = [
#   "xgboost>=2.0",
#   "numpy",
#   "pandas",
# ]
# ///

import gc
import warnings
import numpy as np
import pandas as pd
import xgboost as xgb
from predictor import Predictor

warnings.filterwarnings("ignore")


class SubspaceBlendedPredictor(Predictor):
    def __init__(self):
        self.core_models = []
        self.orth_models = []
        self.seeds = (11, 42, 97, 173)
        self.params = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 0.015,
            "max_depth": 2,
            "eta": 0.028,
            "subsample": 0.78,
            "colsample_bytree": 0.75,
            "min_child_weight": 850,
            "reg_lambda": 22.0,
            "reg_alpha": 2.0,
            "verbosity": 0,
            "nthread": 4,
        }
        self.n_rounds = 28
        self.core_weight = 0.42
        self.orth_weight = 0.91
        self.smooth_span = 96
        self.slow_span = 900
        self.trade_band = 0.22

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

    @staticmethod
    def _row_norm(df: pd.DataFrame) -> pd.DataFrame:
        c = df.sub(df.mean(axis=1), axis=0).fillna(0.0)
        std = c.std(axis=1)
        safe_std = std.where(std > 1e-12, 1.0)
        return c.div(safe_std, axis=0).where(std > 1e-12, 0.0)

    def _build_views(self, features: pd.DataFrame):
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}

        s24 = self._csrank(g[2] - g[4])
        s12 = self._csrank(self._orthogonalize(g[1] - g[2], g[2] - g[4]))
        s13 = self._csrank(self._orthogonalize(g[1] - g[3], g[2] - g[4]))

        core_blocks = [
            s24,
            s12,
            s13,
            (r[2] - r[3]) * r[6],
            (r[2] - r[4]) * r[5],
            (r[1] - r[4]) * r[6],
            r[5] * r[6],
            r[5],
            r[6],
        ]

        d21 = g[2] - g[1]
        s21 = self._csrank(d21)
        s31 = self._csrank(self._orthogonalize(g[3] - g[1], d21))
        s41 = self._csrank(self._orthogonalize(g[4] - g[1], d21))

        orth_blocks = [
            s21,
            s31,
            s41,
            (r[2] - r[1]) * r[3],
            (r[3] - r[1]) * r[4],
            (r[4] - r[2]) * r[1],
            r[2] * r[3],
            r[1] * r[4],
            (r[1] ** 2) - (r[4] ** 2),
            (r[2] ** 2) - (r[3] ** 2),
        ]

        tickers = list(s24.columns)
        X_core = np.hstack(
            [b[tickers].to_numpy(dtype=np.float32).reshape(-1, 1) for b in core_blocks]
        )
        X_orth = np.hstack(
            [b[tickers].to_numpy(dtype=np.float32).reshape(-1, 1) for b in orth_blocks]
        )
        return X_core, X_orth, tickers, s24.index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X_core, X_orth, tickers, _ = self._build_views(features)
        y = target[tickers].to_numpy(dtype=np.float32).reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X_core).all(axis=1) & np.isfinite(X_orth).all(axis=1)

        if np.sum(ok) < 100:
            self.core_models = []
            self.orth_models = []
            return

        d_core = xgb.DMatrix(X_core[ok], label=y[ok])
        d_orth = xgb.DMatrix(X_orth[ok], label=y[ok])

        self.core_models = [
            xgb.train(dict(self.params, seed=s), d_core, num_boost_round=self.n_rounds)
            for s in self.seeds
        ]
        self.orth_models = [
            xgb.train(dict(self.params, seed=s + 101), d_orth, num_boost_round=self.n_rounds)
            for s in self.seeds
        ]

        del X_core, X_orth, y, d_core, d_orth
        gc.collect()

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X_core, X_orth, tickers, index = self._build_views(features)
        if not self.core_models or not self.orth_models:
            return pd.DataFrame(0.0, index=index, columns=tickers, dtype=np.float64)

        dc = xgb.DMatrix(np.nan_to_num(X_core, nan=0.0))
        do = xgb.DMatrix(np.nan_to_num(X_orth, nan=0.0))

        raw_c = np.mean([m.predict(dc) for m in self.core_models], axis=0)
        raw_o = np.mean([m.predict(do) for m in self.orth_models], axis=0)

        p_core = pd.DataFrame(raw_c.reshape(-1, len(tickers)), index=index, columns=tickers)
        p_orth = pd.DataFrame(raw_o.reshape(-1, len(tickers)), index=index, columns=tickers)

        p_orth_pure = self._orthogonalize(p_orth, p_core)

        u_core = self._row_norm(p_core)
        u_orth = self._row_norm(p_orth_pure)

        blended = self.core_weight * u_core + self.orth_weight * u_orth
        blended = blended.sub(blended.mean(axis=1), axis=0).fillna(0.0)

        sm = blended.ewm(span=self.smooth_span, min_periods=1).mean()
        tilt = sm.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        sig = (sm - tilt).fillna(0.0)

        z = self._row_norm(sig).clip(-2.6, 2.6)
        target_pos = z.sub(z.mean(axis=1), axis=0).fillna(0.0)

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
