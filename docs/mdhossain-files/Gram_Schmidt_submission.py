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
            "eta": 0.028,
            "subsample": 0.78,
            "colsample_bytree": 0.72,
            "min_child_weight": 950,
            "reg_lambda": 25.0,
            "reg_alpha": 2.0,
            "verbosity": 0,
            "nthread": 4,
        }
        self.n_rounds = 26

        self.ema1_span = 220
        self.ema2_span = 140
        self.slow_span = 1850
        self.warmup_bars = 48
        self.trade_band = 0.36

    @staticmethod
    def _robust_tanh(df: pd.DataFrame) -> pd.DataFrame:
        med = df.median(axis=1)
        mad = (df.sub(med, axis=0)).abs().median(axis=1).replace(0.0, np.nan)
        z = df.sub(med, axis=0).div(1.4826 * mad, axis=0).fillna(0.0)
        return np.tanh(0.68 * z)

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).to_numpy(dtype=np.float64).reshape(-1, 1)
        denom = 0.5 * np.maximum(n - 1.0, 1.0)
        return ((r - 0.5 * (n + 1.0)) / denom).fillna(0.0)

    @staticmethod
    def _orthogonalize(target_df: pd.DataFrame, basis_df: pd.DataFrame) -> pd.DataFrame:
        t_c = target_df.sub(target_df.mean(axis=1), axis=0).fillna(0.0)
        b_c = basis_df.sub(basis_df.mean(axis=1), axis=0).fillna(0.0)
        num = (t_c * b_c).sum(axis=1)
        den = (b_c * b_c).sum(axis=1)
        beta = np.where(den > 1e-12, num / np.where(den > 1e-12, den, 1.0), 0.0)
        return t_c.sub(b_c.mul(beta, axis=0), axis=0)

    def _project_out_consensus(
        self,
        df: pd.DataFrame,
        bases: list[pd.DataFrame],
    ) -> pd.DataFrame:
        # Modified Gram-Schmidt orthogonalization against consensus city basis vectors
        res = df.sub(df.mean(axis=1), axis=0).fillna(0.0)
        for b in bases:
            res = self._orthogonalize(res, b)
        return res

    def _design(self, features: pd.DataFrame):
        # 100% contemporaneous cross-sectional features (zero rolling windows)
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}
        t = {i: self._robust_tanh(g[i]) for i in range(1, 7)}

        # Consensus city subspace basis (reconstructs the crowded city axes to project out)
        b_t6 = t[6]
        b_t5 = t[5]
        b_24 = self._orthogonalize(t[2] - t[4], b_t6)
        b_31 = self._orthogonalize(self._orthogonalize(t[3] - t[1], b_t6), b_24)
        consensus_bases = [b_t6, b_t5, b_24, b_31]

        def clean_block(raw_df: pd.DataFrame) -> pd.DataFrame:
            return self._csrank(self._project_out_consensus(raw_df, consensus_bases))

        # Orthogonal nonlinear rank-order, quadratic, and cross-feature copula blocks
        quad_56 = clean_block((r[5] ** 2) - (r[6] ** 2))
        quad_24 = clean_block((r[2] ** 2) - (r[4] ** 2))
        cubic_6 = clean_block((r[6] ** 3) - 0.6 * r[6])
        cubic_5 = clean_block((r[5] ** 3) - 0.6 * r[5])

        asym_14_56 = clean_block((r[1] - r[4]) * (r[5] - r[6]))
        asym_23_56 = clean_block((r[2] - r[3]) * (r[5] + r[6]))
        asym_13_45 = clean_block((r[1] - r[3]) * (r[4] - r[5]))

        sign_sq_16 = clean_block(np.sign(r[1]) * (r[6] ** 2) - np.sign(r[6]) * (r[1] ** 2))
        sign_sq_35 = clean_block(np.sign(r[3]) * (r[5] ** 2) - np.sign(r[5]) * (r[3] ** 2))
        orth_12 = clean_block(g[1] - g[2])
        orth_34 = clean_block(g[3] - g[4])

        blocks = [
            quad_56,
            quad_24,
            cubic_6,
            cubic_5,
            asym_14_56,
            asym_23_56,
            asym_13_45,
            sign_sq_16,
            sign_sq_35,
            orth_12,
            orth_34,
        ]

        tickers = list(quad_56.columns)
        X = np.hstack(
            [d[tickers].to_numpy(dtype=np.float64).reshape(-1, 1) for d in blocks]
        )
        bases_aligned = [b[tickers] for b in consensus_bases]
        return X, tickers, quad_56.index, bases_aligned

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _, _ = self._design(features)
        y_df = target[tickers].sub(target[tickers].mean(axis=1), axis=0)
        y = y_df.to_numpy(dtype=np.float64).reshape(-1)

        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        dtrain = xgb.DMatrix(X[ok], label=y[ok])

        self.models = []
        for s in self.seeds:
            p = dict(self.params, seed=s)
            self.models.append(xgb.train(p, dtrain, num_boost_round=self.n_rounds))

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        assert len(self.models) > 2
        X, tickers, index, consensus_bases = self._design(features)
        dtest = xgb.DMatrix(np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0))

        raw = np.mean([m.predict(dtest) for m in self.models], axis=0)
        pred = pd.DataFrame(raw.reshape(-1, len(tickers)), index=index, columns=tickers)

        # Enforce exact orthogonality against the consensus city subspace on predictions
        pred = self._project_out_consensus(pred, consensus_bases)

        lp1 = pred.ewm(span=self.ema1_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.ema2_span, min_periods=1).mean()
        slow = lp2.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        signal = (lp2 - slow).fillna(0.0)

        p = signal.sub(signal.mean(axis=1), axis=0).fillna(0.0)
        scale = p.std(axis=1).replace(0.0, np.nan)
        z = p.div(scale, axis=0).fillna(0.0).clip(-3.0, 3.0)
        target_pos = np.sign(z) * (z.abs() ** 1.35)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

        n_rows, n_cols = target_pos.shape
        ramp = np.minimum(
            np.arange(1, n_rows + 1, dtype=np.float64) / max(self.warmup_bars, 1), 1.0
        ).reshape(-1, 1)
        arr = np.asarray(target_pos.values, dtype=np.float64) * ramp

        held = np.zeros_like(arr)
        curr = np.zeros(n_cols, dtype=np.float64)
        band = self.trade_band
        for t in range(n_rows):
            diff = arr[t] - curr
            move = np.sign(diff) * np.maximum(np.abs(diff) - band, 0.0)
            curr = curr + move
            held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0)
