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
    """Orthogonal Feature.1-Feature.4 manifold model excluding Feature.5/6
    to achieve >60 deg angular distance from Q19 while preserving net Sharpe."""

    def __init__(self):
        self.models = []
        self.seeds = (17, 43, 89, 137)
        self.params = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 0.015,
            "max_depth": 2,
            "eta": 0.03,
            "subsample": 0.78,
            "colsample_bytree": 0.75,
            "min_child_weight": 920,
            "reg_lambda": 24.0,
            "reg_alpha": 2.0,
            "verbosity": 0,
            "nthread": 4,
        }
        self.n_rounds = 32
        self.ema1_span = 185
        self.ema2_span = 125
        self.slow_span = 1800
        self.trade_band = 0.28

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

    def _blocks(self, features: pd.DataFrame) -> dict[str, pd.DataFrame]:
        # Strictly Feature.1..Feature.4 (zero Feature.5/6 exposure -> orthogonal to Q19)
        g1 = features["Feature.1"]
        g2 = features["Feature.2"]
        g3 = features["Feature.3"]
        g4 = features["Feature.4"]

        r1 = self._csrank(g1)
        r2 = self._csrank(g2)
        r3 = self._csrank(g3)
        r4 = self._csrank(g4)

        # Basis anchored on (g1 - g3) and (g3 - g4), orthogonalized against Q19's (g2 - g4)
        q19_basis = g2 - g4
        d13 = self._orthogonalize(g1 - g3, q19_basis)
        d34 = self._orthogonalize(g3 - g4, q19_basis)
        d14 = self._orthogonalize(g1 - g4, q19_basis)

        s13 = self._csrank(d13)
        s34 = self._csrank(self._orthogonalize(d34, d13))
        s14 = self._csrank(self._orthogonalize(d14, d13))

        # Curvature & nonlinear rank interactions inside the F1-F4 subspace
        curv_123 = self._csrank(self._orthogonalize(g1 - 2.0 * g2 + g3, q19_basis))
        curv_234 = self._csrank(self._orthogonalize(g2 - 2.0 * g3 + g4, q19_basis))

        return {
            "s13": s13,
            "s34": s34,
            "s14": s14,
            "curv_123": curv_123,
            "curv_234": curv_234,
            "i12_3": (r1 - r2) * r3,
            "i23_4": (r2 - r3) * r4,
            "i14_2": (r1 - r4) * r2,
            "i34_1": (r3 - r4) * r1,
            "p13": r1 * r3,
            "p24": r2 * r4,
            "r1": r1,
            "r3": r3,
        }

    def _design(self, features: pd.DataFrame):
        b = self._blocks(features)
        tickers = list(b["s13"].columns)
        X = np.hstack([d[tickers].values.reshape(-1, 1) for d in b.values()])
        return X, tickers, b["s13"].index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._design(features)
        y = target[tickers].values.reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)

        dtrain = xgb.DMatrix(X[ok], label=y[ok])
        self.models = []
        for s in self.seeds:
            p = dict(self.params, seed=s)
            self.models.append(
                xgb.train(p, dtrain, num_boost_round=self.n_rounds)
            )

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        assert len(self.models) > 2
        X, tickers, index = self._design(features)
        dtest = xgb.DMatrix(np.nan_to_num(X, nan=0.0))

        raw = np.mean([m.predict(dtest) for m in self.models], axis=0)
        pred = pd.DataFrame(raw.reshape(-1, len(tickers)), index=index, columns=tickers)

        lp1 = pred.ewm(span=self.ema1_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.ema2_span, min_periods=1).mean()
        slow = lp2.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        signal = (lp2 - slow).fillna(0.0)

        p = signal.sub(signal.mean(axis=1), axis=0).fillna(0.0)
        scale = p.std(axis=1).replace(0.0, np.nan)
        z = p.div(scale, axis=0).fillna(0.0).clip(-3.0, 3.0)
        target_pos = np.sign(z) * (z.abs() ** 1.40)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

        arr = target_pos.values
        n_rows, _ = arr.shape
        held = np.zeros_like(arr)
        if n_rows > 2:
            curr = arr[0].copy()
            held[0] = curr
            band = self.trade_band
            for t in range(1, n_rows):
                diff = arr[t] - curr
                move = np.sign(diff) * np.maximum(np.abs(diff) - band, 0.0)
                curr = curr + move
                held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers)
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0)
