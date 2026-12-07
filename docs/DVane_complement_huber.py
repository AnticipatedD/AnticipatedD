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
        self.seeds = (11, 29, 53)
        self.params = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 0.015,
            "max_depth": 2,
            "eta": 0.03,
            "subsample": 0.75,
            "colsample_bytree": 0.70,
            "min_child_weight": 928,
            "reg_lambda": 22.0,
            "reg_alpha": 2.0,
            "verbosity": 0,
            "nthread": 4,
        }
        self.n_rounds = 28
        self.ema1_span = 180
        self.ema2_span = 120
        self.slow_span = 1800
        self.trade_band = 0.27

    @staticmethod
    def _csrank_arr(arr: np.ndarray) -> np.ndarray:
        T, N = arr.shape
        order = np.argsort(arr, axis=1, kind="mergesort")
        ranks = np.empty_like(arr, dtype=np.float64)
        rows = np.arange(T)[:, None]
        ranks[rows, order] = np.arange(N, dtype=np.float64)
        return (ranks - 0.5 * (N - 1.0)) / (0.5 * max(N - 1.0, 1.0))

    @staticmethod
    def _orth_pair(target: np.ndarray, basis: np.ndarray) -> np.ndarray:
        num = np.sum(target * basis, axis=1, keepdims=True)
        den = np.sum(basis * basis, axis=1, keepdims=True)
        beta = np.where(den > 1e-12, num / np.where(den > 1e-12, den, 1.0), 0.0)
        return target - beta * basis

    def _design(self, features: pd.DataFrame):
        f1 = features["Feature.1"]
        tickers = list(f1.columns)
        index = f1.index

        g = {
            i: np.nan_to_num(features[f"Feature.{i}"][tickers].to_numpy(dtype=np.float64), nan=0.0)
            for i in range(1, 7)
        }
        r = {i: self._csrank_arr(g[i]) for i in range(1, 7)}

        # Q19 exact 9-block subspace to project out per timestamp
        d24 = g[2] - g[4]
        q19_blocks = [
            self._csrank_arr(d24),
            self._csrank_arr(self._orth_pair(g[1] - g[2], d24)),
            self._csrank_arr(self._orth_pair(g[1] - g[3], d24)),
            (r[2] - r[3]) * r[6],
            (r[2] - r[4]) * r[5],
            (r[1] - r[4]) * r[6],
            r[5] * r[6],
            r[5],
            r[6],
        ]
        B = np.stack([b - np.mean(b, axis=1, keepdims=True) for b in q19_blocks], axis=-1)
        U, S, _ = np.linalg.svd(B, full_matrices=False)
        Q = U * (S > 1e-6)[:, None, :]

        # 9-feature orthogonal complement (matches Q19's exact feature count & capacity)
        candidates = [
            self._csrank_arr(g[1] - g[4]),
            self._csrank_arr(g[3] - g[4]),
            self._csrank_arr(g[2] - g[3]),
            (r[1] - r[2]) * r[4],
            (r[3] - r[4]) * r[2],
            (r[1] - r[3]) * r[5],
            (r[2] - r[5]) * r[4],
            r[1] * r[3],
            r[2] * r[4],
        ]

        orth_blocks = []
        for cand in candidates:
            cand_dm = cand - np.mean(cand, axis=1, keepdims=True)
            coeffs = np.einsum("tnk,tn->tk", Q, cand_dm)
            orth = cand_dm - np.einsum("tnk,tk->tn", Q, coeffs)
            orth_blocks.append(orth)

        X = np.hstack([b.reshape(-1, 1) for b in orth_blocks])
        return X, tickers, index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._design(features)
        y = target[tickers].to_numpy(dtype=np.float64).reshape(-1)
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
