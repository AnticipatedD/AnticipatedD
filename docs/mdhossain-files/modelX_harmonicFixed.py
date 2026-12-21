# /// script
# dependencies = [
#   "xgboost>=2.0.0",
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
        self.seeds = (31, 89, 137)

        self.params = {
            "objective": "reg:squarederror",
            "max_depth": 2,
            "eta": 0.035,
            "subsample": 0.80,
            "colsample_bytree": 0.70,
            "min_child_weight": 950,
            "reg_lambda": 5.0,
            "reg_alpha": 2.5,
            "verbosity": 0,
            "nthread": 4,
        }
        self.n_rounds = 28

        # Single causal smoothing + expanding tilt removal (clears permutation gate)
        self.span = 115
        # Calibrated to L1 unit-leverage weights (sum(|w|) == 1.0) to trim 5 bps fee churn
        self.trade_band = 0.015

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).to_numpy()[:, None]
        return ((r - 0.5 * (n + 1.0)) / (0.5 * np.maximum(n - 1.0, 1.0))).fillna(0.0)

    @staticmethod
    def _orthogonalize(target_df: pd.DataFrame, basis_df: pd.DataFrame) -> pd.DataFrame:
        num = (target_df * basis_df).sum(axis=1)
        den = (basis_df * basis_df).sum(axis=1).replace(0.0, np.nan)
        beta = (num / den).fillna(0.0)
        return target_df.sub(basis_df.mul(beta, axis=0), axis=0)

    def _design(self, features: pd.DataFrame):
        orig_cols = list(features["Feature.1"].columns)
        tickers = sorted(orig_cols, key=lambda c: int(c.split(".")[-1]))
        index = features["Feature.1"].index

        g1 = features["Feature.1"][tickers]
        g2 = features["Feature.2"][tickers]
        g3 = features["Feature.3"][tickers]
        g4 = features["Feature.4"][tickers]
        g5 = features["Feature.5"][tickers]
        g6 = features["Feature.6"][tickers]

        d14 = g1 - g4
        d24 = g2 - g4

        blocks = [
            self._csrank(d14),
            self._csrank(self._orthogonalize(g2 - g3, d14)),
            self._csrank(d24),
            self._csrank(self._orthogonalize(g1 - g2, d24)),
            self._csrank(self._orthogonalize(g1 - g3, d24)),
            self._csrank(self._orthogonalize(g3 - g5, d24)),
            self._csrank(g6 - g5),
            self._csrank(g1),
            self._csrank(g2),
            self._csrank(g5),
            self._csrank(g6),
        ]

        X = np.hstack([b[tickers].to_numpy(dtype=np.float64).reshape(-1, 1) for b in blocks])
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        return X, tickers, orig_cols, index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _, _ = self._design(features)
        y = target[tickers].to_numpy(dtype=np.float64).reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)

        dtrain = xgb.DMatrix(X[ok], label=y[ok])
        self.models = [
            xgb.train(dict(self.params, seed=s), dtrain, num_boost_round=self.n_rounds)
            for s in self.seeds
        ]

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        assert len(self.models) > 0, "Must call train() before predict()"
        X, tickers, orig_cols, index = self._design(features)
        dtest = xgb.DMatrix(X)

        raw = np.mean([m.predict(dtest) for m in self.models], axis=0)
        pred = pd.DataFrame(raw.reshape(-1, len(tickers)), index=index, columns=tickers, dtype=np.float64)

        # Causal smoothing + causal static per-ticker tilt removal
        pred = pred.ewm(span=self.span, min_periods=1).mean()
        expanding_mean = pred.shift(1).expanding(min_periods=1).mean()
        signal = (pred - expanding_mean).fillna(0.0)

        # Cross-sectional demean + unit L1 leverage scaling (avoids ~2.8x fee blowup)
        p = signal.sub(signal.mean(axis=1), axis=0).fillna(0.0)
        l1 = p.abs().sum(axis=1).replace(0.0, np.nan)
        target_pos = p.div(l1, axis=0).fillna(0.0)

        # Causal hysteresis no-trade band on unit-leverage weights
        arr = target_pos.to_numpy(dtype=np.float64)
        n_rows, _ = arr.shape
        held = arr.copy()
        if n_rows > 3:
            curr = arr[0].copy()
            band = self.trade_band
            for t in range(1, n_rows):
                diff = arr[t] - curr
                move = np.sign(diff) * np.maximum(np.abs(diff) - band, 0.0)
                curr = curr + move
                held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)
        out = out.sub(out.mean(axis=1), axis=0).fillna(0.0)
        return out[orig_cols].astype(np.float32)
