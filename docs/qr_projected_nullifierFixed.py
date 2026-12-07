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


class RegimeModulatedRidgePredictor(Predictor):
    def __init__(self):
        self.weights = None
        self.ridge_alpha = 6000.0
        self.smooth_span = 64
        self.slow_span = 640
        self.trade_band = 0.28

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        """Contemporaneous cross-sectional rank normalized to [-1, 1]."""
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).values.reshape(-1, 1)
        return (r - 0.5 * (n + 1.0)) / (0.5 * np.maximum(n - 1.0, 1.0))

    @staticmethod
    def _orthogonalize(target_df: pd.DataFrame, basis_df: pd.DataFrame) -> pd.DataFrame:
        """Cross-sectionally project target_df orthogonal to basis_df per row."""
        num = (target_df * basis_df).sum(axis=1)
        den = (basis_df * basis_df).sum(axis=1).replace(0.0, np.nan)
        beta = (num / den).fillna(0.0)
        return target_df.sub(basis_df.mul(beta, axis=0), axis=0)

    def _design(self, features: pd.DataFrame):
        # Strictly contemporaneous features only
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}

        # Cubic tail emphasis (isolates extreme cross-sectional ranks from center noise)
        c = {i: r[i] ** 3 for i in range(1, 7)}

        # Cross-sectional dispersion regime per hour (broadcast across tickers)
        disp = pd.DataFrame(
            np.column_stack([g[i].std(axis=1).values for i in range(1, 7)]),
            index=g[1].index,
        )
        disp_norm = disp.div(disp.median(axis=1).replace(0.0, np.nan), axis=0).fillna(1.0)
        regime_high = np.tanh(disp_norm[0] - 1.0)
        regime_low = np.tanh(disp_norm[4] - 1.0)

        # Orthogonalized higher-order spreads & regime-modulated interactions
        o35 = self._csrank(self._orthogonalize(g[3] - g[5], g[1] - g[2]))
        o46 = self._csrank(self._orthogonalize(g[4] - g[6], g[2] - g[5]))
        o26 = self._csrank(self._orthogonalize(g[2] - g[6], g[3] - g[4]))

        blocks = [
            c[1], c[2], c[3], c[4], c[5], c[6],
            o35, o46, o26,
            (c[1] - c[4]) * r[5],
            (c[2] - c[5]) * r[6],
            (c[3] - c[6]) * r[1],
            (r[1] * r[2]) - (r[4] * r[5]),
            (r[2] * r[6]) - (r[3] * r[5]),
            r[1].mul(regime_high, axis=0),
            r[4].mul(regime_high, axis=0),
            r[3].mul(regime_low, axis=0),
            r[6].mul(regime_low, axis=0),
        ]

        tickers = list(blocks[0].columns)
        X = np.hstack([b[tickers].values.reshape(-1, 1) for b in blocks])
        return X, tickers, blocks[0].index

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
        self.weights = np.linalg.solve(XtX + self.ridge_alpha * np.eye(n_feat), Xty)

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
        sig = (sm - tilt).fillna(0.0)

        p = sig.sub(sig.mean(axis=1), axis=0).fillna(0.0)
        std = p.std(axis=1)
        safe_std = std.where(std > 1e-12, 1.0)
        z = p.div(safe_std, axis=0).where(std > 1e-12, 0.0).clip(-1.12, 1.12)
        target_pos = z.sub(z.mean(axis=1), axis=0).fillna(0.0)

        arr = np.asarray(target_pos.values, dtype=np.float64)
        held = arr.copy()
        if len(arr) > 0:
            curr = arr[0].copy()
            band = self.trade_band
            for t in range(1, len(arr)):
                diff = arr[t] - curr
                curr = curr + np.sign(diff) * np.maximum(np.abs(diff) - band, 0.0)
                held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0) 
