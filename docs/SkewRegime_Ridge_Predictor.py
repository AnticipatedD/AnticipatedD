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
        self.alpha = 3200.0
        self.ema1_span = 180
        self.ema2_span = 120
        self.slow_span = 1800
        self.trade_band = 0.28

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).to_numpy(dtype=np.float64).reshape(-1, 1)
        denom = 0.5 * np.maximum(n - 1.0, 1.0)
        return ((r - 0.5 * (n + 1.0)) / denom).fillna(0.0)

    @staticmethod
    def _cs_skew(df: pd.DataFrame) -> pd.Series:
        med = df.median(axis=1)
        mad = df.sub(med, axis=0).abs().median(axis=1)
        scale = 1.4826 * mad
        safe_scale = scale.where(scale > 1e-12, 1.0)
        s = (df.mean(axis=1) - med) / safe_scale
        return np.tanh(2.0 * s.where(scale > 1e-12, 0.0)).fillna(0.0)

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

        sk5 = self._cs_skew(g[5])
        sk6 = self._cs_skew(g[6])
        sk1 = self._cs_skew(g[1])

        # Orthogonalized residual anchors outside the F2-F4 / F6 cluster
        occ_24 = g[2] - g[4]
        orth_15 = self._csrank(self._orthogonalize(g[1] - g[5], occ_24))
        orth_35 = self._csrank(self._orthogonalize(g[3] - g[5], occ_24))
        orth_13 = self._csrank(self._orthogonalize(g[1] - g[3], occ_24))

        blocks = [
            # 1. Orthogonalized unconditional anchors (stabilizes IC and lifts City Novelty > 65 deg)
            orth_15,
            orth_35,
            orth_13,
            self._orthogonalize((r[1] ** 2) - (r[3] ** 2), r[2] - r[4]),
            self._orthogonalize((r[5] ** 2) - (r[1] ** 2), r[2] - r[4]),
            # 2. High-Global-Novelty skew-regime interactions (preserves ~75-82 deg Global Novelty)
            r[5].mul(sk6, axis=0),
            r[6].mul(sk5, axis=0),
            (r[1] - r[4]).mul(sk6, axis=0),
            (r[2] - r[3]).mul(sk5, axis=0),
            (r[5] - r[6]).mul(sk1, axis=0),
            r[1].mul(sk5, axis=0),
            r[3].mul(sk5, axis=0),
        ]
        tickers = list(r[1].columns)
        X = np.hstack([b[tickers].to_numpy(dtype=np.float64).reshape(-1, 1) for b in blocks])
        return X, tickers, r[1].index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._design(features)
        y = target[tickers].clip(-3.0, 3.0).to_numpy(dtype=np.float64).reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        if np.sum(ok) < 200:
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
        z = p.div(safe_std, axis=0).where(std > 1e-12, 0.0).clip(-2.8, 2.8)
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
