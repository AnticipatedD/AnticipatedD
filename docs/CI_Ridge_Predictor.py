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


class CopulaInteractionRidgePredictor(Predictor):
    def __init__(self):
        self.model = None
        self.alpha = 100.0
        self.smooth_span = 84
        self.slow_span = 840
        self.trade_band = 0.18

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        return (df.rank(axis=1, pct=True, method="average") - 0.5).fillna(0.0)

    @staticmethod
    def _orth_subspace(target_df: pd.DataFrame, basis_list: list[pd.DataFrame]) -> pd.DataFrame:
        res = target_df.sub(target_df.mean(axis=1), axis=0).fillna(0.0)
        for b in basis_list:
            b_c = b.sub(b.mean(axis=1), axis=0).fillna(0.0)
            num = (res * b_c).sum(axis=1)
            den = (b_c * b_c).sum(axis=1)
            beta = np.where(den > 1e-12, num / np.where(den > 1e-12, den, 1.0), 0.0)
            res = res.sub(b_c.mul(beta, axis=0), axis=0)
        return res

    def _design(self, features: pd.DataFrame):
        r = [self._csrank(features[f"Feature.{i}"]) for i in range(1, 7)]
        r1, r2, r3, r4, r5, r6 = r

        interactions = [
            r1 * r5, r1 * r6,
            r2 * r5, r2 * r6,
            r3 * r5, r3 * r6,
            r4 * r5, r4 * r6,
            r5 * r6,
            r1 * r2 * r5,
            r3 * r4 * r6,
            (r1 - r4) * (r5 - r6),
            (r2 - r3) * (r5 + r6),
        ]

        blocks = [self._csrank(self._orth_subspace(term, r)) for term in interactions]
        tickers = list(r1.columns)
        X = np.hstack([b[tickers].to_numpy(dtype=np.float64).reshape(-1, 1) for b in blocks])
        return X, tickers, r1.index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._design(features)
        y_rank = self._csrank(target[tickers]).to_numpy(dtype=np.float64).reshape(-1)
        ok = np.isfinite(y_rank) & np.isfinite(X).all(axis=1)
        if np.sum(ok) < 50:
            self.model = None
            return
        self.model = Ridge(alpha=self.alpha, fit_intercept=False)
        self.model.fit(X[ok], y_rank[ok])

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, tickers, index = self._design(features)
        if self.model is None:
            return pd.DataFrame(0.0, index=index, columns=tickers, dtype=np.float64)

        raw = self.model.predict(np.nan_to_num(X, nan=0.0))
        pred = pd.DataFrame(raw.reshape(-1, len(tickers)), index=index, columns=tickers)
        pred = pred.sub(pred.mean(axis=1), axis=0).fillna(0.0)

        sm = pred.ewm(span=self.smooth_span, min_periods=1).mean()
        tilt = sm.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        sig = (sm - tilt).fillna(0.0)

        p = sig.sub(sig.mean(axis=1), axis=0).fillna(0.0)
        std = p.std(axis=1)
        safe_std = std.where(std > 1e-12, 1.0)
        z = p.div(safe_std, axis=0).where(std > 1e-12, 0.0).clip(-2.6, 2.6)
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
