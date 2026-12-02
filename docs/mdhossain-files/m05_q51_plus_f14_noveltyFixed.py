# /// script
# dependencies = [
#   "lightgbm>=4.0",
#   "scikit-learn>=1.3",
#   "numpy",
#   "pandas",
# ]
# ///

import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import Ridge
from predictor import Predictor

warnings.filterwarnings("ignore")


class MyPredictor(Predictor):
    def __init__(self):
        self.ridge = Ridge(alpha=5000.0, fit_intercept=False)
        self.lgb_models = []
        self.seeds = (23, 41, 103)
        self.lgb_params = {
            "objective": "huber",
            "alpha": 0.02,
            "boosting_type": "gbdt",
            "num_leaves": 2,          # Depth-1 stumps prevent noise memorization
            "max_depth": 1,
            "learning_rate": 0.03,
            "subsample": 0.70,
            "subsample_freq": 1,
            "colsample_bytree": 0.70,
            "min_child_samples": 1500,
            "reg_alpha": 5.0,
            "reg_lambda": 50.0,
            "n_estimators": 20,
            "n_jobs": 4,
            "verbose": 0,
        }
        self.ema_span = 12
        self.trade_band = 0.08

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).values.reshape(-1, 1)
        return (r - 0.5 * (n + 1.0)) / (0.5 * np.maximum(n - 1.0, 1.0))

    @staticmethod
    def _cs_norm(df: pd.DataFrame) -> pd.DataFrame:
        p = df.sub(df.mean(axis=1), axis=0).fillna(0.0)
        return p.div(p.std(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0)

    def _design(self, features: pd.DataFrame):
        gs = [features[f"Feature.{i}"] for i in range(1, 7)]
        rs = [self._csrank(g) for g in gs]

        blocks = []
        # 1. Clean cross-sectional ranks & key pairwise spreads
        blocks.extend(rs)
        blocks.append(self._csrank(gs[1] - gs[3]))  # d24
        blocks.append(self._csrank(gs[0] - gs[4]))  # d15
        blocks.append(self._csrank(gs[5] - gs[2]))  # d63

        # 2. Causal temporal dynamics (fast minus slow EWM of ranks)
        for r in rs:
            fast = r.ewm(span=5, min_periods=1).mean()
            slow = r.ewm(span=30, min_periods=1).mean()
            blocks.append(self._csrank(fast - slow))

        tickers = list(rs[0].columns)
        X = np.hstack([b[tickers].values.reshape(-1, 1) for b in blocks])
        return X, tickers, rs[0].index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._design(features)
        # Train on cross-sectionally normalized target to isolate pure relative alpha
        y_df = self._cs_norm(target[tickers]).clip(-3.0, 3.0)
        y = y_df.values.reshape(-1)

        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X_ok, y_ok = np.nan_to_num(X[ok]), y[ok]

        self.ridge.fit(X_ok, y_ok)
        self.lgb_models = [
            lgb.LGBMRegressor(**dict(self.lgb_params, random_state=s)).fit(X_ok, y_ok)
            for s in self.seeds
        ]

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, tickers, index = self._design(features)
        X_clean = np.nan_to_num(X, nan=0.0)

        p_lin = self.ridge.predict(X_clean)
        p_lgb = np.mean([m.predict(X_clean) for m in self.lgb_models], axis=0)

        pred = pd.DataFrame(
            (0.60 * p_lin + 0.40 * p_lgb).reshape(-1, len(tickers)),
            index=index,
            columns=tickers,
        )

        # Light causal smoothing + cross-sectional normalization
        smoothed = self._cs_norm(pred).ewm(span=self.ema_span, min_periods=1).mean()
        target_pos = self._cs_norm(smoothed).clip(-2.0, 2.0)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

        arr = np.asarray(target_pos.values, dtype=np.float64)
        n_rows = arr.shape[0]
        held = arr.copy()
        if n_rows > 1:
            curr = arr[0].copy()
            for t in range(1, n_rows):
                diff = arr[t] - curr
                curr = curr + np.sign(diff) * np.maximum(np.abs(diff) - self.trade_band, 0.0)
                held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0)
