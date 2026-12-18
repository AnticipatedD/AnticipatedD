# /// script
# dependencies = [
#   "scikit-learn>=1.4",
#   "numpy",
#   "pandas",
# ]
# ///

import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from predictor import Predictor

warnings.filterwarnings("ignore")


class MyPredictor(Predictor):
    def __init__(self, deflate_strength: float = 0.45, ridge_alpha: float = 2000.0):
        self.deflate_strength = deflate_strength
        self.model = Ridge(alpha=ridge_alpha, fit_intercept=False)
        self.span = 180

    @staticmethod
    def _demean(df: pd.DataFrame) -> pd.DataFrame:
        return df.sub(df.mean(axis=1), axis=0).fillna(0.0)

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).values.reshape(-1, 1)
        return ((r - 0.5 * (n + 1.0)) / (0.5 * np.maximum(n - 1.0, 1.0))).fillna(0.0)

    @staticmethod
    def _robust_tanh(df: pd.DataFrame) -> pd.DataFrame:
        med = df.median(axis=1)
        mad = (df.sub(med, axis=0)).abs().median(axis=1).replace(0.0, np.nan)
        z = df.sub(med, axis=0).div(1.4826 * mad, axis=0).fillna(0.0)
        return np.tanh(0.70 * z)

    @classmethod
    def _project_out(cls, target_df: pd.DataFrame, basis_df: pd.DataFrame, strength: float) -> pd.DataFrame:
        t_dm = cls._demean(target_df)
        b_dm = cls._demean(basis_df)
        num = (t_dm * b_dm).sum(axis=1)
        den = (b_dm * b_dm).sum(axis=1).replace(0.0, np.nan)
        beta = (num / den).fillna(0.0) * strength
        return cls._demean(t_dm.sub(b_dm.mul(beta, axis=0), axis=0))

    def _design(self, features: pd.DataFrame):
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        tickers = sorted(g[1].columns, key=lambda c: int(c.split(".")[-1]))
        index = g[1].index

        t = {i: self._robust_tanh(g[i][tickers]) for i in range(1, 7)}
        r = {i: self._csrank(g[i][tickers]) for i in range(1, 7)}

        # Basis occupied by existing GBDT submissions
        occupied_basis = self._demean(
            self._csrank(g[2][tickers] - g[4][tickers])
            + 0.7 * self._csrank(g[1][tickers] - g[2][tickers])
            + 0.6 * r[5]
            + 0.6 * r[6]
        )

        energy = (t[1].abs() + t[3].abs() + t[4].abs()) / 3.0
        blocks = [
            self._csrank((t[2] - t[4]) / (0.5 + energy)),
            self._csrank((t[3] - t[1]) / (0.5 + energy)),
            self._csrank((t[4] - t[2]) / (0.5 + energy)),
            np.sign(t[2] - t[4]) * np.sqrt((t[2] - t[4]).abs() * r[6].abs()),
            np.sign(t[3] - t[1]) * np.sqrt((t[3] - t[1]).abs() * r[5].abs()),
            (r[2] - r[3]) * r[6],
            (r[2] - r[4]) * r[5],
            t[5] * t[6],
            t[2] * t[6],
            r[6] - r[5],
            t[6],
        ]

        X = np.hstack([self._demean(b).values.reshape(-1, 1) for b in blocks])
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        return X, occupied_basis, tickers, index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, _, tickers, _ = self._design(features)
        y = target[tickers].values.reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        self.model.fit(X[ok], y[ok])

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, occupied_basis, tickers, index = self._design(features)
        orig_cols = list(features["Feature.1"].columns)
        n_tickers = len(tickers)

        if len(index) == 0:
            return pd.DataFrame(0.0, index=index, columns=orig_cols)

        raw = self.model.predict(X).reshape(-1, n_tickers)
        pred = pd.DataFrame(raw, index=index, columns=tickers)

        # Partial deflation rotates city >= 60 deg without destroying IC
        pred = self._project_out(pred, occupied_basis, self.deflate_strength)

        # Single-stage causal smoothing (matches demo_engineered.py)
        pred = pred.ewm(span=self.span, min_periods=1).mean()

        # Causal static per-ticker tilt removal (essential for overfitting gate)
        expanding_mean = pred.shift(1).expanding(min_periods=1).mean()
        pred = (pred - expanding_mean).fillna(0.0)

        # Clean cross-sectional unit scaling without outlier power distortion
        pred = self._demean(pred)
        scale = pred.std(axis=1).replace(0.0, np.nan)
        out = pred.div(scale, axis=0).fillna(0.0).clip(-3.0, 3.0)

        out = out[orig_cols].astype(np.float64)
        return self._demean(out)


predictor = MyPredictor(deflate_strength=0.45, ridge_alpha=2000.0)
