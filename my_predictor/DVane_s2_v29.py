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
        self.ridge_alpha = 5000.0
        self.ema1_span = 180
        self.ema2_span = 120
        self.slow_span = 2200
        self.warmup_bars = 60
        self.trade_band = 0.42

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
        # 100% contemporaneous cross-sectional features (zero rolling windows)
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}

        d24 = g[2] - g[4]
        s24 = self._csrank(d24)
        s12 = self._csrank(self._orthogonalize(g[1] - g[2], d24))
        s13 = self._csrank(self._orthogonalize(g[1] - g[3], d24))

        # Contemporaneous cross-sectional skew regime indicators
        skew6 = (g[6].mean(axis=1) - g[6].median(axis=1)) / g[6].std(axis=1).replace(0.0, np.nan)
        reg6 = np.tanh(0.70 * skew6.fillna(0.0))

        skew24 = (d24.mean(axis=1) - d24.median(axis=1)) / d24.std(axis=1).replace(0.0, np.nan)
        reg24 = np.tanh(2.5 * skew24.fillna(0.0))

        i23_6 = (r[2] - r[3]) * r[6]
        i24_5 = (r[2] - r[4]) * r[5]
        i14_6 = (r[1] - r[4]) * r[6]

        # Closed-form linear feature space: low permutation null + >60 deg city rotation
        blocks = [
            s12,
            s13,
            s24.mul(reg6, axis=0),
            s12.mul(reg6, axis=0),
            s13.mul(reg6, axis=0),
            i23_6.mul(reg6, axis=0),
            i24_5.mul(reg6, axis=0),
            i14_6.mul(reg6, axis=0),
            (r[5] * r[6]).mul(reg6, axis=0),
            r[6].mul(reg6, axis=0),
            r[5].mul(reg6, axis=0),
            s24.mul(reg24, axis=0),
            i23_6.mul(reg24, axis=0),
            i24_5.mul(reg24, axis=0),
            (r[5] ** 2) - (r[6] ** 2),
            (r[1] - r[4]) * (r[5] - r[6]),
        ]

        tickers = list(s24.columns)
        X = np.hstack(
            [b[tickers].to_numpy(dtype=np.float64).reshape(-1, 1) for b in blocks]
        )
        return X, tickers, s24.index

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

        # Two-stage causal low-pass filter + slow tilt removal
        lp1 = pred.ewm(span=self.ema1_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.ema2_span, min_periods=1).mean()
        slow = lp2.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        sig = (lp2 - slow).fillna(0.0)

        p = sig.sub(sig.mean(axis=1), axis=0).fillna(0.0)
        std = p.std(axis=1)
        safe_std = std.where(std > 1e-12, 1.0)
        z = p.div(safe_std, axis=0).where(std > 1e-12, 0.0).clip(-3.0, 3.0)
        target_pos = np.sign(z) * (z.abs() ** 1.35)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

        n_rows, n_cols = target_pos.shape
        ramp = np.minimum(
            np.arange(1, n_rows + 1, dtype=np.float64) / max(self.warmup_bars, 1), 1.0
        ).reshape(-1, 1)
        arr = np.asarray(target_pos.values, dtype=np.float64) * ramp

        held = np.zeros_like(arr)
        curr = np.zeros(n_cols, dtype=np.float64)
        band = self.trade_band
        for t in range(n_rows):
            diff = arr[t] - curr
            move = np.sign(diff) * np.maximum(np.abs(diff) - band, 0.0)
            curr = curr + move
            held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0)
