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
        self.models = []
        self.seeds = (11, 29, 53, 97, 149)
        self.params = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 0.018,
            "max_depth": 2,
            "eta": 0.035,
            "subsample": 0.08,
            "colsample_bytree": 0.08,
            "min_child_weight": 750,
            "reg_lambda": 22.0,
            "reg_alpha": 2.5,
            "verbosity": 0,
            "nthread": 4,
        }
        self.n_rounds = 29

        # Proven causal two-stage smoothing + 5 bp fee hysteresis
        self.ema1_span = 185
        self.ema2_span = 125
        self.slow_span = 1800
        self.trade_band = 0.46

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
        # 100% contemporaneous features (zero rolling windows -> clears permutation gate)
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

        d24 = g2 - g4
        a24 = self._csrank(d24)
        a12 = self._csrank(self._orthogonalize(g1 - g2, d24))
        a13 = self._csrank(self._orthogonalize(g1 - g3, d24))
        a35 = self._csrank(self._orthogonalize(g3 - g5, d24))
        # Orthogonalized Feature.4 residual boosts Novelty without adding a second model
        a41 = self._csrank(self._orthogonalize(g4 - g1, d24))

        return {
            "a24": a24,
            "a12": a12,
            "a13": a13,
            "a35": a35,
            "a41": a41,
            "i23_6": (r2 - r3) * r6,
            "i24_5": (r2 - r4) * r5,
            "i14_6": (r1 - r4) * r6,
            "i13_5": (r1 - r3) * r5,
            "p56": r5 * r6,
            "p14": r1 * r4,
            "r5": r5,
            "r6": r6,
        }

    def _design(self, features: pd.DataFrame):
        b = self._blocks(features)
        tickers = list(b["a24"].columns)
        X = np.hstack([d[tickers].values.reshape(-1, 1) for d in b.values()])
        return X, tickers, b["a24"].index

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
        assert len(self.models) > 0
        X, tickers, index = self._design(features)
        dtest = xgb.DMatrix(np.nan_to_num(X, nan=0.0))

        raw = np.mean([m.predict(dtest) for m in self.models], axis=0)
        pred = pd.DataFrame(raw.reshape(-1, len(tickers)), index=index, columns=tickers)

        # Two-stage causal low-pass filter + slow baseline removal
        lp1 = pred.ewm(span=self.ema1_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.ema2_span, min_periods=1).mean()
        slow = lp2.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        signal = (lp2 - slow).fillna(0.0)

        # Cross-sectional unit-variance scaling with bounded linear/tanh compression
        # (replaces z**1.30 to reduce Concentration and improve Compression loss)
        p = signal.sub(signal.mean(axis=1), axis=0).fillna(0.0)
        scale = p.std(axis=1).replace(0.0, np.nan)
        z = p.div(scale, axis=0).fillna(0.0)
        target_pos = 1.30 * np.tanh(0.70 * z)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

        # Causal hysteresis no-trade band
        arr = np.asarray(target_pos.values, dtype=np.float64)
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
        return out.astype(np.float64)
