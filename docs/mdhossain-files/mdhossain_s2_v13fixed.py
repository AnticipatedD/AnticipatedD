# /// script
# dependencies = [
#   "xgboost>=2.0",
#   "numpy",
#   "pandas",
# ]
# ///

import gc
import warnings
import numpy as np
import pandas as pd
import xgboost as xgb
from predictor import Predictor

warnings.filterwarnings("ignore")


class MyPredictor(Predictor):
    def __init__(self):
        self.models = []
        self.seeds = (31, 89, 53, 173, 257)
        self.params = {
            "objective": "reg:squarederror",
            "max_depth": 2,
            "eta": 0.035,
            "subsample": 0.80,
            "colsample_bytree": 0.80,
            "min_child_weight": 950,
            "reg_lambda": 22.0,
            "reg_alpha": 2.0,
            "verbosity": 0,
            "nthread": 4,
        }
        self.n_rounds = 28
        self.fast_span = 96
        self.tilt_span = 480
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
        g1 = features["Feature.1"]
        g2 = features["Feature.2"]
        g3 = features["Feature.3"]
        g4 = features["Feature.4"]
        g5 = features["Feature.5"]
        g6 = features["Feature.6"]

        r1 = self._csrank(g1)
        r2 = self._csrank(g2)
        r3 = self._csrank(g3)
        r4 = self._csrank(g4)
        r5 = self._csrank(g5)
        r6 = self._csrank(g6)

        d24 = r2 - r4
        s24 = self._csrank(d24)
        s12 = self._csrank(self._orthogonalize(r1 - r2, d24))
        s13 = self._csrank(self._orthogonalize(r1 - r3, d24))
        s35_orth = self._csrank(self._orthogonalize(r3 - r5, r6))
        s46_orth = self._csrank(self._orthogonalize(r4 - r6, r5))
        s56_orth = self._csrank(self._orthogonalize(r5 - r6, r1 - r4))
        s23_orth = self._csrank(self._orthogonalize(r2 - r3, r6))

        blocks = [
            s24,
            s12,
            s13,
            s35_orth,
            s46_orth,
            s56_orth,
            s23_orth,
            r5,
        ]

        tickers = list(s24.columns)
        X = np.hstack([b[tickers].to_numpy(dtype=np.float32).reshape(-1, 1) for b in blocks])
        return X, tickers, s24.index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._design(features)
        y = target[tickers].to_numpy(dtype=np.float32).reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)

        dtrain = xgb.DMatrix(X[ok], label=y[ok])
        self.models = [
            xgb.train(dict(self.params, seed=s), dtrain, num_boost_round=self.n_rounds)
            for s in self.seeds
        ]

        del X, y, dtrain
        gc.collect()

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        assert len(self.models) > 0
        X, tickers, index = self._design(features)
        dtest = xgb.DMatrix(np.nan_to_num(X, nan=0.0))

        raw = np.mean([m.predict(dtest) for m in self.models], axis=0)
        pred = pd.DataFrame(raw.reshape(-1, len(tickers)), index=index, columns=tickers)
        pred = pred.sub(pred.mean(axis=1), axis=0)

        sm = pred.ewm(span=self.fast_span, min_periods=1).mean()
        tilt = sm.shift(1).ewm(span=self.tilt_span, min_periods=1).mean()
        signal = (sm - tilt).fillna(0.0)

        p = signal.sub(signal.mean(axis=1), axis=0).fillna(0.0)
        scale = p.std(axis=1).replace(0.0, np.nan)
        z = p.div(scale, axis=0).fillna(0.0).clip(-2.5, 2.5)

        arr = np.asarray(z.values, dtype=np.float64)
        n_rows, _ = arr.shape
        held = arr.copy()
        if n_rows > 1:
            curr = arr[0].copy()
            band = self.trade_band
            for t in range(1, n_rows):
                diff = arr[t] - curr
                move = np.sign(diff) * np.maximum(np.abs(diff) - band, 0.0)
                curr = curr + move
                held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0).astype(np.float64)
