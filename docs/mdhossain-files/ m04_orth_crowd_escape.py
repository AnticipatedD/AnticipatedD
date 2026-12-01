# /// script
# dependencies = [
#   "xgboost>=2.0",
#   "numpy",
#   "pandas",
# ]
# ///

import warnings
import numpy as np
import pandas as pd
import xgboost as xgb
from predictor import Predictor

warnings.filterwarnings("ignore")


class MyPredictor(Predictor):
    def __init__(self):
        self.models = []
        self.seeds = (11, 29, 53, 97, 149)
        self.params = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 0.015,
            "max_depth": 2,
            "eta": 0.035,
            "subsample": 0.78,
            "colsample_bytree": 0.75,
            "min_child_weight": 850,
            "reg_lambda": 20.0,
            "reg_alpha": 2.0,
            "verbosity": 0,
            "nthread": 4,
        }
        self.ema1_span = 185
        self.ema2_span = 125
        self.slow_span = 1800
        self.trade_band = 0.22

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).values.reshape(-1, 1)
        return (r - 0.5 * (n + 1.0)) / (0.5 * np.maximum(n - 1.0, 1.0))

    @staticmethod
    def _orthogonalize(target_df: pd.DataFrame, basis_df: pd.DataFrame) -> pd.DataFrame:
        num = (target_df * basis_df).sum(axis=1)
        den = (basis_df * basis_df).sum(axis=1).replace(0.0, np.nan)
        beta = (num / den).fillna(0.0)
        return target_df.sub(basis_df.mul(beta, axis=0), axis=0)

    def _design(self, features: pd.DataFrame):
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}
        d24 = g[2] - g[4]
        s24 = self._csrank(d24)
        blocks = [
            s24,
            self._csrank(self._orthogonalize(g[1] - g[2], d24)),
            self._csrank(self._orthogonalize(g[1] - g[3], d24)),
            self._csrank(self._orthogonalize(g[3] - g[5], d24)),
            (r[2] - r[3]) * r[6],
            (r[2] - r[4]) * r[5],
            (r[1] - r[4]) * r[6],
            (r[1] - r[3]) * r[5],
            r[5] * r[6],
            r[5],
            r[6],
        ]
        tickers = list(s24.columns)
        crowd_basis = (r[5][tickers] + r[6][tickers] - r[3][tickers]).fillna(0.0)
        X = np.hstack([b[tickers].values.reshape(-1, 1) for b in blocks])
        return X, crowd_basis, tickers, s24.index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, _, tickers, _ = self._design(features)
        y = target[tickers].values.reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        dtrain = xgb.DMatrix(X[ok], label=y[ok])
        self.models = [
            xgb.train(dict(self.params, seed=s), dtrain, num_boost_round=29)
            for s in self.seeds
        ]

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, crowd_basis, tickers, index = self._design(features)
        raw = np.mean([m.predict(xgb.DMatrix(np.nan_to_num(X, nan=0.0))) for m in self.models], axis=0)
        pred = pd.DataFrame(raw.reshape(-1, len(tickers)), index=index, columns=tickers)

        # Partial Gram-Schmidt orthogonalization against crowd consensus
        pred_orth = self._orthogonalize(pred, crowd_basis)
        pred = 0.65 * pred_orth + 0.35 * pred

        lp1 = pred.ewm(span=self.ema1_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.ema2_span, min_periods=1).mean()
        slow = lp2.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        signal = (lp2 - slow).fillna(0.0)

        p = signal.sub(signal.mean(axis=1), axis=0).fillna(0.0)
        scale = p.std(axis=1).replace(0.0, np.nan)
        target_pos = p.div(scale, axis=0).fillna(0.0).clip(-2.0, 2.0)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

        arr = np.asarray(target_pos.values, dtype=np.float64)
        held = arr.copy()
        if arr.shape[0] > 1:
            curr = arr[0].copy()
            for t in range(1, arr.shape[0]):
                diff = arr[t] - curr
                curr = curr + np.sign(diff) * np.maximum(np.abs(diff) - self.trade_band, 0.0)
                held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0)
