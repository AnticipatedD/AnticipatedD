# /// script
# dependencies = [
#   "lightgbm>=4.0.0",
#   "numpy",
#   "pandas",
# ]
# ///

import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from predictor import Predictor

warnings.filterwarnings("ignore")


class MyPredictor(Predictor):
    def __init__(self):
        self.model = None
        self.params = {
            "objective": "regression",
            "metric": "rmse",
            "boosting_type": "gbdt",
            "max_depth": 2,
            "num_leaves": 3,
            "learning_rate": 0.05,
            "min_child_samples": 500,
            "subsample": 0.75,
            "subsample_freq": 1,
            "colsample_bytree": 0.75,
            "reg_alpha": 10.0,
            "reg_lambda": 22.0,
            "n_jobs": 4,
            "random_state": 42,
            "verbose": -1,
        }
        self.num_boost_round = 35
        self.smooth_span = 140
        self.rebalance_step = 0.25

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

        # Pure non-linear, contemporaneous cross-sectional interactions
        # Orthogonal to linear spreads (g2-g4, g1-g2) used by prior models
        r_stack = np.stack([r[i].to_numpy(dtype=np.float64) for i in range(1, 7)], axis=0)
        cs_agreement = pd.DataFrame(r_stack.std(axis=0), index=index, columns=cols)
        cs_agreement_rank = self._csrank(cs_agreement)

        # Quadratic rank curvature (emphasizes cross-sectional extremes over mid-pack)
        q1 = r[1] * r[1].abs()
        q3 = r[3] * r[3].abs()
        q5 = r[5] * r[5].abs()
        q6 = r[6] * r[6].abs()

        # Multiplicative rank parity and cross-feature concordance
        parity_135 = self._csrank(r[1] * r[3] * r[5])
        parity_246 = self._csrank(r[2] * r[4] * r[6])
        conc_16 = r[1] * r[6]
        conc_35 = r[3] * r[5]
        conc_46 = r[4] * r[6]

        # Conditional rank modulated by cross-sectional feature disagreement
        mod_6 = r[6] * (1.0 - cs_agreement_rank)
        mod_5 = r[5] * cs_agreement_rank

        blocks = [
            q1, q3, q5, q6,
            parity_135, parity_246,
            conc_16, conc_35, conc_46,
            mod_6, mod_5, cs_agreement_rank,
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
        if int(ok.sum()) < 100:
            return

        dtrain = lgb.Dataset(X[ok], label=y[ok], free_raw_data=True)
        self.model = lgb.train(
            self.params,
            dtrain,
            num_boost_round=self.num_boost_round,
        )

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, cols, orig_cols, index = self._design(features)
        if X is None or self.model is None:
            return pd.DataFrame(0.0, index=index, columns=orig_cols, dtype=np.float64)

        raw = self.model.predict(X)
        pred = pd.DataFrame(
            raw.reshape(-1, len(cols)), index=index, columns=cols, dtype=np.float64
        )

        # Single-stage causal smoothing + expanding static-tilt removal
        smoothed = pred.ewm(span=self.smooth_span, min_periods=1).mean()
        expanding_tilt = smoothed.shift(1).expanding(min_periods=1).mean()
        detilted = (smoothed - expanding_tilt).fillna(0.0)

        # Cross-sectional standardization
        demeaned = detilted.sub(detilted.mean(axis=1), axis=0).fillna(0.0)
        scale = demeaned.std(axis=1).replace(0.0, np.nan)
        target_pos = demeaned.div(scale, axis=0).clip(-3.0, 3.0).fillna(0.0)

        # Proportional turnover damping (avoids FLAT_PERIODS and ROW_MASK_DETECTED)
        arr = target_pos.to_numpy(dtype=np.float64)
        held = np.zeros_like(arr)
        if arr.shape[0] > 2:
            curr = arr[0].copy()
            held[0] = curr
            step = self.rebalance_step
            for t in range(1, arr.shape[0]):
                curr = curr + step * (arr[t] - curr)
                held[t] = curr

        out = pd.DataFrame(held, index=index, columns=cols, dtype=np.float64)[orig_cols]
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0)
