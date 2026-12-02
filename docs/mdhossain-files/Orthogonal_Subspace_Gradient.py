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


class OrthogonalSubspacePredictor(Predictor):
    def __init__(self):
        self.models = []
        self.seeds = (19, 47, 83, 131)
        self.params = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 0.015,
            "max_depth": 2,
            "eta": 0.025,
            "subsample": 0.78,
            "colsample_bytree": 0.72,
            "min_child_weight": 900,
            "reg_lambda": 24.0,
            "reg_alpha": 2.0,
            "verbosity": 0,
            "nthread": 4,
        }
        self.n_rounds = 26
        self.smooth_span = 88
        self.slow_span = 1100
        self.trade_band = 0.21

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).to_numpy(dtype=np.float64).reshape(-1, 1)
        denom = 0.5 * np.maximum(n - 1.0, 1.0)
        return ((r - 0.5 * (n + 1.0)) / denom).fillna(0.0)

    @staticmethod
    def _orthogonalize_subspace(
        target_df: pd.DataFrame, basis_list: list[pd.DataFrame]
    ) -> pd.DataFrame:
        res = target_df.sub(target_df.mean(axis=1), axis=0).fillna(0.0)
        for b in basis_list:
            b_c = b.sub(b.mean(axis=1), axis=0).fillna(0.0)
            num = (res * b_c).sum(axis=1)
            den = (b_c * b_c).sum(axis=1)
            beta = np.where(den > 1e-12, num / np.where(den > 1e-12, den, 1.0), 0.0)
            res = res.sub(b_c.mul(beta, axis=0), axis=0)
        return res

    def _blocks(self, features: pd.DataFrame) -> dict[str, pd.DataFrame]:
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}

        linear_basis = [
            r[1],
            r[2],
            r[3],
            r[4],
            r[5],
            r[6],
        ]

        candidates = {
            "c14_56": (r[1] - r[4]) * (r[5] - r[6]),
            "c23_56": (r[2] - r[3]) * (r[5] + r[6]),
            "tri_125": r[1] * r[2] * r[5],
            "tri_346": r[3] * r[4] * r[6],
            "quad_56": (r[5] ** 2) - (r[6] ** 2),
            "quad_14": (r[1] ** 2) - (r[4] ** 2),
            "abs_5_r6": r[5].abs() * r[6],
            "abs_6_r5": r[6].abs() * r[5],
            "tanh_16_45": np.tanh(2.0 * r[1] * r[6]) - np.tanh(2.0 * r[4] * r[5]),
            "tanh_25_36": np.tanh(2.0 * r[2] * r[5]) - np.tanh(2.0 * r[3] * r[6]),
        }

        return {
            name: self._csrank(self._orthogonalize_subspace(df, linear_basis))
            for name, df in candidates.items()
        }

    def _design(self, features: pd.DataFrame):
        b = self._blocks(features)
        tickers = list(next(iter(b.values())).columns)
        X = np.hstack(
            [d[tickers].to_numpy(dtype=np.float32).reshape(-1, 1) for d in b.values()]
        )
        return X, tickers, next(iter(b.values())).index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._design(features)
        y = target[tickers].to_numpy(dtype=np.float32).reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)

        if np.sum(ok) < 100:
            self.models = []
            return

        dtrain = xgb.DMatrix(X[ok], label=y[ok])
        self.models = []
        for s in self.seeds:
            p = dict(self.params, seed=s)
            self.models.append(xgb.train(p, dtrain, num_boost_round=self.n_rounds))

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, tickers, index = self._design(features)
        if not self.models:
            return pd.DataFrame(0.0, index=index, columns=tickers, dtype=np.float64)

        dtest = xgb.DMatrix(np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0))
        raw = np.mean([m.predict(dtest) for m in self.models], axis=0)
        pred = pd.DataFrame(raw.reshape(-1, len(tickers)), index=index, columns=tickers)
        pred = pred.sub(pred.mean(axis=1), axis=0).fillna(0.0)

        sm = pred.ewm(span=self.smooth_span, min_periods=1).mean()
        tilt = sm.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        signal = (sm - tilt).fillna(0.0)

        p = signal.sub(signal.mean(axis=1), axis=0).fillna(0.0)
        std = p.std(axis=1)
        safe_std = std.where(std > 1e-12, 1.0)
        z = p.div(safe_std, axis=0).where(std > 1e-12, 0.0).clip(-2.8, 2.8)
        target_pos = np.sign(z) * (z.abs() ** 1.25)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

        arr = np.asarray(target_pos.values, dtype=np.float64)
        n_rows, _ = arr.shape
        held = np.zeros_like(arr)
        if n_rows > 1:
            curr = arr[0].copy()
            held[0] = curr
            band = self.trade_band
            for t in range(1, n_rows):
                diff = arr[t] - curr
                move = np.sign(diff) * np.maximum(np.abs(diff) - band, 0.0)
                curr = curr + move
                held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0).astype(np.float64)
