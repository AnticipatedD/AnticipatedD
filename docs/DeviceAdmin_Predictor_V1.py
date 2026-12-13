# /// script
# dependencies = [
#   "xgboost>=2.0",
#   "numpy",
#   "pandas",
# ]
# ///

import warnings
from itertools import combinations
import numpy as np
import pandas as pd
import xgboost as xgb
from predictor import Predictor

warnings.filterwarnings("ignore")


class MyPredictor(Predictor):
    def __init__(self):
        self.models = []
        self.seeds = (11, 37, 73)
        self.params = {
            "objective": "reg:squarederror",
            "max_depth": 2,
            "eta": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 600,
            "reg_lambda": 5.0,
            "verbosity": 0,
            "nthread": 4,
        }
        self.n_rounds = 35
        self.span = 120

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).to_numpy(dtype=np.float64).reshape(-1, 1)
        denom = 0.5 * np.maximum(n - 1.0, 1.0)
        return ((r - 0.5 * (n + 1.0)) / denom).fillna(0.0)

    def _design(self, features: pd.DataFrame):
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}

        blocks = []
        for i, j in combinations(range(1, 7), 2):
            blocks.append(self._csrank(r[i] - r[j]))

        for i, j in ((1, 2), (1, 3), (2, 4), (3, 5), (4, 6), (5, 6)):
            blocks.append(self._csrank(r[i] * r[j]))

        for i, j, k in ((1, 2, 3), (1, 4, 6), (2, 3, 5), (2, 5, 6), (3, 4, 6)):
            blocks.append(self._csrank((r[i] - r[j]) * r[k]))

        tickers = list(r[1].columns)
        X = np.hstack(
            [b[tickers].to_numpy(dtype=np.float64).reshape(-1, 1) for b in blocks]
        )
        return X, tickers, r[1].index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._design(features)
        y = target[tickers].to_numpy(dtype=np.float64).reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X_ok, y_ok = X[ok], y[ok]

        if len(y_ok) < 500:
            raise ValueError("Insufficient finite training rows.")

        self.models = []
        for s in self.seeds:
            p = dict(self.params, seed=s)
            dmat = xgb.DMatrix(X_ok, label=y_ok)
            self.models.append(xgb.train(p, dmat, num_boost_round=self.n_rounds))

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        assert len(self.models) == len(self.seeds)
        X, tickers, index = self._design(features)
        dmat = xgb.DMatrix(np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0))

        raw = np.mean([m.predict(dmat) for m in self.models], axis=0)
        pred = pd.DataFrame(raw.reshape(-1, len(tickers)), index=index, columns=tickers)

        pred = pred.ewm(span=self.span, min_periods=1).mean()
        expanding_mean = pred.shift(1).expanding(min_periods=1).mean()
        pred = (pred - expanding_mean).fillna(0.0)

        out = pred.sub(pred.mean(axis=1), axis=0).fillna(0.0)
        return out
