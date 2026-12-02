# /// script
# dependencies = [
#   "numpy",
#   "pandas",
# ]
# ///

import warnings
import numpy as np
import pandas as pd
from predictor import Predictor

warnings.filterwarnings("ignore")


class DispersionKernelRidgePredictor(Predictor):
    def __init__(self):
        self.weights = None
        self.ridge_alpha = 3500.0
        self.smooth_span = 96
        self.slow_span = 1200
        self.rebalance_alpha = 0.035

    @staticmethod
    def _robust_tanh(df: pd.DataFrame) -> pd.DataFrame:
        med = df.median(axis=1)
        diff = df.sub(med, axis=0)
        mad = diff.abs().median(axis=1)
        scale = 1.4826 * mad
        safe_scale = scale.where(scale > 1e-12, 1.0)
        z = diff.div(safe_scale, axis=0).where(scale > 1e-12, 0.0)
        return np.tanh(0.65 * z).fillna(0.0)

    @staticmethod
    def _orthogonalize_subspace(
        target_df: pd.DataFrame, basis_list: list[pd.DataFrame]
    ) -> pd.DataFrame:
        res = target_df.sub(target_df.mean(axis=1), axis=0).fillna(0.0)
        for b in basis_list:
            b_c = b.sub(b.mean(axis=1), axis=0).fillna(0.0)
            num = (res * b_c).sum(axis=1)
            den = (b_c * b_c).sum(axis=1)
            beta = np.where(den > 1e-12, num / np.where(den > 1e-12, den, 1.0), 0.0)
            res = res.sub(b_c.mul(beta, axis=0), axis=0)
        return res

    def _design(self, features: pd.DataFrame):
        t = {i: self._robust_tanh(features[f"Feature.{i}"]) for i in range(1, 7)}
        basis = [t[1], t[2], t[3], t[4], t[5], t[6]]

        energy = (
            t[1].abs() + t[2].abs() + t[3].abs() + t[4].abs() + t[5].abs() + t[6].abs()
        ) / 6.0

        interactions = [
            (t[1] * t[5]) - (t[4] * t[6]),
            (t[2] * t[6]) - (t[3] * t[5]),
            (t[1] - t[2]) * (t[5] + t[6]),
            (t[3] - t[4]) * (t[5] - t[6]),
            (t[5] * t[6]) / (0.4 + energy),
            (t[1] * t[4]) - (t[2] * t[3]),
            (t[5] ** 3) - (t[6] ** 3),
            (t[1] ** 2) * t[6] - (t[4] ** 2) * t[5],
            (t[2] ** 2) * t[5] - (t[3] ** 2) * t[6],
        ]

        blocks = [
            self._orthogonalize_subspace(term, basis)
            for term in interactions
        ]

        tickers = list(t[1].columns)
        X = np.hstack(
            [b[tickers].to_numpy(dtype=np.float64).reshape(-1, 1) for b in blocks]
        )
        return X, tickers, t[1].index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._design(features)
        y_df = target[tickers].sub(target[tickers].mean(axis=1), axis=0)
        y = y_df.to_numpy(dtype=np.float64).reshape(-1)

        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X_ok = X[ok]
        y_ok = y[ok]

        n_feat = X_ok.shape[1]
        if X_ok.shape[0] < n_feat:
            self.weights = np.zeros(n_feat, dtype=np.float64)
            return

        XtX = X_ok.T @ X_ok
        Xty = X_ok.T @ y_ok
        self.weights = np.linalg.solve(
            XtX + self.ridge_alpha * np.eye(n_feat), Xty
        )

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, tickers, index = self._design(features)
        X_clean = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        if self.weights is None:
            raw = np.zeros(X_clean.shape[0], dtype=np.float64)
        else:
            raw = X_clean @ self.weights

        pred = pd.DataFrame(raw.reshape(-1, len(tickers)), index=index, columns=tickers)
        pred = pred.sub(pred.mean(axis=1), axis=0).fillna(0.0)

        sm = pred.ewm(span=self.smooth_span, min_periods=1).mean()
        tilt = sm.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        signal = (sm - tilt).fillna(0.0)

        p = signal.sub(signal.mean(axis=1), axis=0).fillna(0.0)
        std = p.std(axis=1)
        safe_std = std.where(std > 1e-12, 1.0)
        z = p.div(safe_std, axis=0).where(std > 1e-12, 0.0).clip(-2.5, 2.5)
        z = z.sub(z.mean(axis=1), axis=0).fillna(0.0)

        tracked = z.ewm(alpha=self.rebalance_alpha, adjust=False).mean()
        tracked = tracked.sub(tracked.mean(axis=1), axis=0).fillna(0.0)

        t_std = tracked.std(axis=1)
        safe_t_std = t_std.where(t_std > 1e-12, 1.0)
        out = tracked.div(safe_t_std, axis=0).where(t_std > 1e-12, 0.0).clip(-2.5, 2.5)
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0).astype(np.float64)
