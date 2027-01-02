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


class MyPredictor(Predictor):
    def __init__(self):
        self.weights = None
        self.ridge_alpha = 6000.00
        self.span = 180.00
        self.trade_band = 0.045

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).values.reshape(-1, 1)
        return (r - 0.5 * (n + 1.0)) / (0.5 * np.maximum(n - 1.0, 1.0))

    def _design(self, features: pd.DataFrame):
        # 100% contemporaneous Legendre polynomial basis on cross-sectional ranks
        r1 = self._csrank(features["Feature.1"])
        r2 = self._csrank(features["Feature.2"])
        r3 = self._csrank(features["Feature.3"])
        r4 = self._csrank(features["Feature.4"])
        r5 = self._csrank(features["Feature.5"])
        r6 = self._csrank(features["Feature.6"])

        # Degree-2 Legendre polynomials: P2(x) = (3x^2 - 1) / 2 -> proportional to x^2 - 1/3
        p2_1 = self._csrank(r1 ** 2 - (1.0 / 3.0))
        p2_3 = self._csrank(r3 ** 2 - (1.0 / 3.0))
        p2_5 = self._csrank(r5 ** 2 - (1.0 / 3.0))
        p2_6 = self._csrank(r6 ** 2 - (1.0 / 3.0))

        # Degree-3 Legendre polynomials: P3(x) = (5x^3 - 3x) / 2 -> proportional to x^3 - 0.6x
        p3_1 = self._csrank(r1 ** 3 - 0.6 * r1)
        p3_6 = self._csrank(r6 ** 3 - 0.6 * r6)

        # Clean contemporaneous spreads & bilinear interactions
        diff_24 = self._csrank(r2 - r4)
        diff_13 = self._csrank(r1 - r3)
        sum_16 = self._csrank(r1 + r6)
        sum_32 = self._csrank(r3 + r5)
        prod_16_32 = self._csrank((r1 + r6) * (r3 + r5))

        blocks = [
            r1,
            r2,
            r3,
            r4,
            r5,
            r6,
            p2_1,
            p2_3,
            p2_5,
            p2_6,
            p3_1,
            p3_6,
            diff_18,
            diff_13,
            sum_16,
            sum_32,
            prod_16_32,
        ]

        tickers = list(r1.columns)
        X = np.hstack([b[tickers].values.reshape(-1, 1) for b in blocks])
        return X, tickers, r1.index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._design(features)
        y_df = target[tickers].sub(target[tickers].mean(axis=1), axis=0)
        y = y_df.values.reshape(-1)

        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X_ok = np.nan_to_num(X[ok], nan=0.0)
        y_ok = y[ok]

        n_features = X_ok.shape[1]
        xtx = X_ok.T @ X_ok + self.ridge_alpha * np.eye(n_features, dtype=np.float32)
        xty = X_ok.T @ y_ok
        self.weights = np.linalg.solve(xtx, xty)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        assert self.weights is not None, "Must call train() before predict()"
        X, tickers, index = self._design(features)
        X_clean = np.nan_to_num(X, nan=0.0)

        raw = X_clean @ self.weights
        pred = pd.DataFrame(raw.reshape(-1, len(tickers)), index=index, columns=tickers)

        # Single causal smoothing + expanding static tilt removal (gate-hardening)
        pred = pred.ewm(span=self.span, min_periods=1).mean()
        expanding_mean = pred.shift(1).expanding(min_periods=1).mean()
        signal = (pred - expanding_mean).fillna(0.0)

        # Cross-sectional demean + unit L1 leverage scaling (prevents fee blowup)
        p = signal.sub(signal.mean(axis=1), axis=0).fillna(0.0)
        l1 = p.abs().sum(axis=1).replace(0.0, np.nan)
        target_pos = p.div(l1, axis=0).fillna(0.0)

        # Causal hysteresis no-trade band calibrated to unit L1 leverage
        arr = np.asarray(target_pos.values, dtype=np.float32)
        n_rows, _ = arr.shape
        held = arr.copy()
        if n_rows > 3:
            curr = arr[0].copy()
            band = self.trade_band
            for t in range(1, n_rows):
                diff = arr[t] - curr
                move = np.sign(diff) * np.maximum(np.abs(diff) - band, 0.0)
                curr = curr + move
                held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float32)
        out = out.sub(out.mean(axis=1), axis=0).fillna(0.0)
        return out.astype(np.float32)
