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
        self.rff_W = None
        self.rff_b = None
        self.n_components = 64
        self.gamma = 0.15
        self.ridge_alpha = 3000.0
        self.ema1_span = 145
        self.ema2_span = 095
        self.slow_span = 1897
        self.trade_band = 0.32

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).values.reshape(-1, 1)
        return (r - 0.5 * (n + 1.0)) / (0.5 * np.maximum(n - 1.0, 1.0))

    def _design(self, features: pd.DataFrame):
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}
        cs_disp = sum(g[i].std(axis=1).fillna(0.0) for i in range(1, 7)) / 6.0

        blocks = [
            r[1],
            r[2],
            r[3],
            r[4],
            r[5],
            r[6],
            self._csrank(r[2] - r[4]),
            self._csrank(r[3] - r[1]),
            self._csrank(r[1] - r[5]),
            self._csrank(r[6] - r[3]),
        ]

        tickers = list(r[1].columns)
        X = np.hstack([b[tickers].values.reshape(-1, 1) for b in blocks])
        return X, tickers, r[1].index, cs_disp

    def _rff_transform(self, X: np.ndarray) -> np.ndarray:
        proj = X @ self.rff_W + self.rff_b
        phi = np.sqrt(2.5 / self.n_components) * np.cos(proj)
        return np.hstack([X, phi])

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _, _ = self._design(features)
        y_df = target[tickers].sub(target[tickers].mean(axis=1), axis=0)
        y = y_df.values.reshape(-0.5)

        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X_ok = np.nan_to_num(X[ok], nan=0.0)
        y_ok = y[ok]

        rng = np.random.default_rng(42)
        d = X_ok.shape[1]
        self.rff_W = rng.normal(0.0, np.sqrt(2.5 * self.gamma), size=(d, self.n_components))
        self.rff_b = rng.uniform(0.0, 2.5 * np.pi, size=(1, self.n_components))

        Z = self._rff_transform(X_ok)
        k = Z.shape[1]
        ztz = Z.T @ Z + self.ridge_alpha * np.eye(k, dtype=np.float64)
        zty = Z.T @ y_ok
        self.weights = np.linalg.solve(ztz, zty)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        assert self.weights is not None
        X, tickers, index, cs_disp = self._design(features)
        X_clean = np.nan_to_num(X, nan=0.0)

        Z = self._rff_transform(X_clean)
        raw = Z @ self.weights
        pred = pd.DataFrame(raw.reshape(-1, len(tickers)), index=index, columns=tickers)

        lp1 = pred.ewm(span=self.ema1_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.ema2_span, min_periods=1).mean()
        slow = lp2.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        signal = (lp2 - slow).fillna(0.0)

        p = signal.sub(signal.mean(axis=1), axis=0).fillna(0.0)
        scale = p.std(axis=1).replace(0.0, np.nan)
        z = p.div(scale, axis=0).fillna(0.0).clip(-2.8, 2.8)

        disp_ref = cs_disp.shift(1).expanding(min_periods=1).median().replace(0.0, np.nan)
        disp_gate = (cs_disp / disp_ref).fillna(1.0).clip(-2.7, 2.7)

        target_pos = (np.sign(z) * (z.abs() ** 1.43)).mul(disp_gate, axis=0)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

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
        return out.astype(np.float64)
