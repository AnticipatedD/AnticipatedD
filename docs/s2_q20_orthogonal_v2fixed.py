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


class MyPredictor(Predictor):
    """Contemporaneous cross-sectional interaction model with causal EWM
    smoothing and hysteresis turnover control for AlphaNova Season 2."""

    def __init__(self):
        self.models = []
        self.seeds = [31, 89, 173],
        self.params = {
            "objective": "reg:squarederror",
            "max_depth": 4,
            "eta": 0.05,
            "subsample": 0.08,
            "colsample_bytree": 0.08,
            "min_child_weight": 1000,
            "reg_lambda": 5.0,
            "reg_alpha": 1.0,
            "verbosity": 0,
            "nthread": 4,
        }
        self.n_rounds = 35

        # Causal smoothing & position sizing (fixed lookback, row-shift invariant)
        self.fast_span = 24
        self.med_span = 96
        self.slow_baseline_span = 480
        self.trade_band = 0.20

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        """Contemporaneous cross-sectional rank normalized to [-1, 1]."""
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).values.reshape(-1, 1)
        return (r - 0.5 * (n + 1.0)) / (0.5 * np.maximum(n - 1.0, 1.0))

    @staticmethod
    def _cs_zscore(df: pd.DataFrame, clip: float = 4.0) -> pd.DataFrame:
        """Contemporaneous cross-sectional robust z-score."""
        med = df.median(axis=1)
        mad = df.sub(med, axis=0).abs().median(axis=1)
        scale = (1.4826 * mad).replace(0.0, np.nan)
        z = df.sub(med, axis=0).div(scale, axis=0).fillna(0.0)
        return z.clip(-clip, clip)

    @staticmethod
    def _orthogonalize(target_df: pd.DataFrame, basis_df: pd.DataFrame) -> pd.DataFrame:
        """Cross-sectionally project target_df orthogonal to basis_df per row."""
        num = (target_df * basis_df).sum(axis=1)
        den = (basis_df * basis_df).sum(axis=1).replace(0.0, np.nan)
        beta = (num / den).fillna(0.0)
        return target_df.sub(basis_df.mul(beta, axis=0), axis=0)

    def _design(self, features: pd.DataFrame):
        # Strictly contemporaneous features only (prevents null inflation in gate)
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}
        t = {i: np.tanh(self._cs_zscore(g[i])) for i in range(1, 7)}

        # Orthogonalized cross-sectional spreads
        d21 = g[2] - g[1]
        s21 = self._csrank(d21)
        s31 = self._csrank(self._orthogonalize(g[3] - g[1], d21))
        s41 = self._csrank(self._orthogonalize(g[4] - g[1], d21))
        s56 = self._csrank(g[5] - g[6])
        s16 = self._csrank(self._orthogonalize(g[1] - g[6], g[5] - g[6]))

        # Nonlinear dispersion-normalized ratios & curvature
        energy_14 = (t[1].abs() + t[2].abs() + t[3].abs() + t[4].abs()) / 4.0
        rat_24 = self._csrank((t[2] - t[4]) / (0.5 + energy_14))
        rat_31 = self._csrank((t[3] - t[1]) / (0.5 + energy_14))
        curv_123 = self._csrank((t[1] - 2.0 * t[2] + t[3]) / (0.5 + energy_14))
        rat_56 = self._csrank((t[5] - t[6]) / (0.5 + 0.5 * (t[5].abs() + t[6].abs())))

        # Cross-sectional rank interactions across all 6 features
        blocks = [
            r[1], r[2], r[3], r[4], r[5], r[6],
            s21, s31, s41, s56, s16,
            rat_24, rat_31, curv_123, rat_56,
            (r[2] - r[1]) * r[3],
            (r[3] - r[1]) * r[4],
            (r[5] - r[6]) * r[1],
            (r[1] - r[2]) * r[6],
            r[2] * r[3],
            r[4] * r[5],
            r[1] * r[6],
        ]

        tickers = sorted(blocks[0].columns, key=lambda c: int(c.split(".")[-1]))
        X = np.hstack([b[tickers].values.reshape(-1, 1) for b in blocks])
        return X, tickers, blocks[0].index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._design(features)
        y = target[tickers].values.reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)

        # Fallback if a shuffled gate batch has degenerate rows
        if int(ok.sum()) < 50:
            X_clean = np.nan_to_num(X, nan=0.0)
            y_clean = np.nan_to_num(y, nan=0.0)
            dtrain = xgb.DMatrix(X_clean, label=y_clean)
        else:
            dtrain = xgb.DMatrix(X[ok], label=y[ok])

        self.models = []
        for s in self.seeds:
            p = dict(self.params, seed=s)
            self.models.append(xgb.train(p, dtrain, num_boost_round=self.n_rounds))

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, tickers, index = self._design(features)
        dtest = xgb.DMatrix(np.nan_to_num(X, nan=0.0))

        raw = np.mean([m.predict(dtest) for m in self.models], axis=0)
        pred = pd.DataFrame(raw.reshape(-1, len(tickers)), index=index, columns=tickers)

        # 1. Two-stage causal low-pass filter to suppress hourly noise
        lp1 = pred.ewm(span=self.fast_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.med_span, min_periods=1).mean()

        # 2. Finite-memory causal slow baseline removal (row-shift invariant)
        slow = lp2.shift(1).ewm(span=self.slow_baseline_span, min_periods=1).mean()
        signal = (lp2 - slow).fillna(0.0)

        # 3. Cross-sectional standardization & soft power scaling
        p = signal.sub(signal.mean(axis=1), axis=0).fillna(0.0)
        scale = p.std(axis=1).replace(0.0, np.nan)
        z = p.div(scale, axis=0).fillna(0.0).clip(-3.0, 3.0)
        target_pos = np.sign(z) * (z.abs() ** 1.35)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

        # 4. Causal hysteresis no-trade band to curb 5 bps L1 turnover drag
        arr = np.asarray(target_pos.values, dtype=np.float64)
        n_rows, _ = arr.shape
        held = arr.copy()
        if n_rows > 2:
            curr = arr[0].copy()
            band = self.trade_band
            for t in range(1, n_rows):
                diff = arr[t] - curr
                move = np.sign(diff) * np.maximum(np.abs(diff) - band, 0.0)
                curr = curr + move
                held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)
        out = out.sub(out.mean(axis=1), axis=0).fillna(0.0)
        return out
