# /// script
# dependencies = [
#   "xgboost>=3.2.0",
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
        self.model = None
        self.params = {
            "objective": "reg:squarederror",
            "max_depth": 2,
            "eta": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 500,
            "reg_lambda": 5.0,
            "verbosity": 0,
            "nthread": 4,
            "seed": 42,
        }
        self.n_rounds = 30
        self.span = 120

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).to_numpy()[:, None]
        return ((r - 0.5 * (n + 1.0)) / (0.5 * np.maximum(n - 1.0, 1.0))).fillna(0.0)

    def _design(self, features: pd.DataFrame):
        orig_cols = list(features["Feature.1"].columns)
        cols = sorted(orig_cols, key=lambda c: int(c.split(".")[-1]))
        index = features["Feature.1"].index
        if len(index) == 0 or len(cols) == 0:
            return None, cols, orig_cols, index

        g = {i: features[f"Feature.{i}"][cols] for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}

        # Cross-sectional feature dispersion across the 6 signals
        r_stack = np.stack([r[i].to_numpy(dtype=np.float64) for i in range(1, 7)], axis=0)
        cs_std = self._csrank(pd.DataFrame(r_stack.std(axis=0), index=index, columns=cols))

        # Base ranks + directional spreads + dispersion-gated ranks
        blocks = [
            r[1], r[2], r[3], r[4], r[5], r[6],
            self._csrank(g[1] - g[2]),
            self._csrank(g[3] - g[4]),
            self._csrank(g[1] - g[3]),
            self._csrank(g[5] - g[6]),
            r[6] * cs_std,
            (r[1] - r[4]) * (1.0 - cs_std),
        ]

        X = np.hstack([b[cols].to_numpy(dtype=np.float64).reshape(-1, 1) for b in blocks])
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        return X, cols, orig_cols, index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, cols, _, index = self._design(features)
        if X is None or len(index) < 20:
            return
        y = target[cols].to_numpy(dtype=np.float64).reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        if int(ok.sum()) < 5:
            return
        self.model = xgb.train(
            self.params,
            xgb.DMatrix(X[ok], label=y[ok]),
            num_boost_round=self.n_rounds,
        )

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, cols, orig_cols, index = self._design(features)
        if X is None or self.model is None:
            return pd.DataFrame(0.0, index=index, columns=orig_cols, dtype=np.float64)

        raw = self.model.predict(xgb.DMatrix(X))
        pred = pd.DataFrame(raw.reshape(-1, len(cols)), index=index, columns=cols, dtype=np.float64)
        pred = pred.ewm(span=self.span, min_periods=1).mean()
        expanding_mean = pred.shift(1).expanding(min_periods=1).mean()
        pred = (pred - expanding_mean).fillna(0.0)
        pred = pred.sub(pred.mean(axis=1), axis=0).fillna(0.0)
        return pred[orig_cols]
