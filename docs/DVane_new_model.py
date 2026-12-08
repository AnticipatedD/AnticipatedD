# /// script
# dependencies = [
#   "scikit-learn>=1.3",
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

class SkewRegimeRidgePredictor(Predictor):
    def __init__(self):
        self.model = None
        self.alpha = 5050.0
        self.ema1_span = 185
        self.ema2_span = 125
        self.slow_span = 1800
        self.trade_band = 0.29

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).to_numpy(dtype=np.float64).reshape(-1, 1)
        denom = 0.5 * np.maximum(n - 1.0, 1.0)
        return ((r - 0.5 * (n + 1.0)) / denom).fillna(0.0)

    @staticmethod
    def _cs_skew(df: pd.DataFrame) -> pd.Series:
        med = df.median(axis=1)
        std = df.std(axis=1).replace(0.0, np.nan)
        raw_skew = ((df.mean(axis=1) - med) / std).fillna(0.0)
        return np.tanh(2.5 * raw_skew)

    def _design(self, features: pd.DataFrame):
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}

        sk5 = self._cs_skew(g[5])
        sk6 = self._cs_skew(g[6])
        sk1 = self._cs_skew(g[1])

        blocks = [
            r[5].mul(sk6, axis=0),
            r[6].mul(sk5, axis=0),
            (r[1] - r[4]).mul(sk6, axis=0),
            (r[2] - r[3]).mul(sk5, axis=0),
            (r[5] - r[6]).mul(sk1, axis=0),
            r[1].mul(sk5, axis=0),
            r[2].mul(sk6, axis=0),
            r[3].mul(sk5, axis=0),
            r[4].mul(sk6, axis=0),
            (r[1] ** 2) - (r[3] ** 2),
            (r[5] ** 2) - (r[6] ** 2),
        ]
        tickers = list(r[1].columns)
        X = np.hstack(
            [b[tickers].to_numpy(dtype=np.float64).reshape(-1, 1) for b in blocks]
        )
        return X, tickers, r[1].index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._design(features)
        y = self._csrank(target[tickers]).to_numpy(dtype=np.float64).reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        if np.sum(ok) < 500:
            self.model = None
            return
        self.model = Ridge(alpha=self.alpha, fit_intercept=False)
        self.model.fit(X[ok], y[ok])

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, tickers, index = self._design(features)
        if self.model is None:
            return pd.DataFrame(0.0, index=index, columns=tickers, dtype=np.float64)

        raw = self.model.predict(np.nan_to_num(X, nan=0.0))
        pred = pd.DataFrame(raw.reshape(-1, len(tickers)), index=index, columns=tickers)
        pred = pred.sub(pred.mean(axis=1), axis=0).fillna(0.0)

        lp1 = pred.ewm(span=self.ema1_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.ema2_span, min_periods=1).mean()
        tilt = lp2.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        sig = (lp2 - tilt).fillna(0.0)

        p = sig.sub(sig.mean(axis=1), axis=0).fillna(0.0)
        std = p.std(axis=1)
        safe_std = std.where(std > 1e-12, 1.0)
        z = p.div(safe_std, axis=0).where(std > 1e-12, 0.0).clip(-3.0, 3.0)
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
