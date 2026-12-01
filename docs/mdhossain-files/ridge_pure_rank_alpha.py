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


class MyPredictor(Predictor):
    def __init__(self):
        self.model = Ridge(alpha=2500.0, fit_intercept=False)
        self.span = 120
        self.trade_band = 0.015

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        # Centered cross-sectional rank in [-0.5, 0.5], preserving NaNs
        return df.rank(axis=1, pct=True, method="average") - 0.5

    @staticmethod
    def _orthogonalize(target_df: pd.DataFrame, basis_df: pd.DataFrame) -> pd.DataFrame:
        num = (target_df * basis_df).sum(axis=1)
        den = (basis_df * basis_df).sum(axis=1).replace(0.0, np.nan)
        beta = (num / den).fillna(0.0)
        return target_df.sub(basis_df.mul(beta, axis=0), axis=0)

    def _design(self, features: pd.DataFrame):
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        r = {i: self._csrank(g[i]).fillna(0.0) for i in range(1, 7)}

        # Contemporaneous cross-sectional ranks + orthogonalized spreads
        d24 = g - g
        s24 = self._csrank(d24).fillna(0.0)
        s12 = self._csrank(self._orthogonalize(g - g, d24)).fillna(0.0)
        s13 = self._csrank(self._orthogonalize(g - g, d24)).fillna(0.0)
        s35 = self._csrank(self._orthogonalize(g - g, d24)).fillna(0.0)
        s46 = self._csrank(self._orthogonalize(g - g, d24)).fillna(0.0)

        blocks = [
            r,
            r,
            r,
            r,
            r,
            r,
            s24,
            s12,
            s13,
            s35,
            s46,
            self._csrank((r - r) * r).fillna(0.0),
            self._csrank((r - r) * r).fillna(0.0),
            self._csrank((r - r) * r).fillna(0.0),
            self._csrank(r * r).fillna(0.0),
        ]

        tickers = list(r.columns)
        X = np.hstack([b[tickers].values.reshape(-1, 1) for b in blocks])
        return X, tickers, r.index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._design(features)
        # Preserve NaNs in target so missing tickers are excluded from training
        y_rank = self._csrank(target[tickers])
        y = y_rank.values.reshape(-1)

        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        self.model.fit(X[ok], y[ok])

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, tickers, index = self._design(features)
        raw = self.model.predict(np.nan_to_num(X, nan=0.0))
        pred = pd.DataFrame(raw.reshape(-1, len(tickers)), index=index, columns=tickers)

        # Single causal EWM + causal expanding static per-instrument tilt removal
        pred = pred.ewm(span=self.span, min_periods=1).mean()
        expanding_mean = pred.shift(1).expanding(min_periods=1).mean()
        signal = (pred - expanding_mean).fillna(0.0)

        # Cross-sectional demean + unit L1 leverage scaling (prevents fee blowup)
        p = signal.sub(signal.mean(axis=1), axis=0).fillna(0.0)
        l1 = p.abs().sum(axis=1).replace(0.0, np.nan)
        target_pos = p.div(l1, axis=0).fillna(0.0)

        # Causal row-by-row hysteresis no-trade band (1D initial row vector)
        arr = np.asarray(target_pos.values, dtype=np.float64)
        n_rows, _ = arr.shape
        held = arr.copy()
        if n_rows > 1:
            curr = arr.copy()
            band = self.trade_band
            for t in range(1, n_rows):
                diff = arr[t] - curr
                move = np.sign(diff) * np.maximum(np.abs(diff) - band, 0.0)
                curr = curr + move
                held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)
        out = out.sub(out.mean(axis=1), axis=0).fillna(0.0)
        return out.astype(np.float64)
