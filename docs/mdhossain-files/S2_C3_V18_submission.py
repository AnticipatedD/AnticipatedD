# /// script
# dependencies = [
#   "lightgbm>=4.0",
#   "scikit-learn>=1.4",
#   "numpy",
#   "pandas",
# ]
# ///

import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import HuberRegressor
from predictor import Predictor

warnings.filterwarnings("ignore")


class MyPredictor(Predictor):
    def __init__(self):
        self.lgb_models = []
        self.huber_model = None
        self.feat_mean = None
        self.feat_std = None
        self.seeds = (17, 43, 89)

        self.lgb_params = {
            "objective": "huber",
            "alpha": 0.015,
            "boosting_type": "gbdt",
            "extra_trees": False,
            "num_leaves": 5,
            "max_depth": 2,
            "learning_rate": 0.035,
            "subsample": 0.70,
            "subsample_freq": 1,
            "colsample_bytree": 0.72,
            "min_child_samples": 928,
            "reg_alpha": 2.0,
            "reg_lambda": 22.0,
            "n_estimators": 30,
            "n_jobs": 4,
            "verbose": 0,
        }

        # Finite causal exponential kernel lengths (strictly invariant to row padding)
        self.fast_len = 185
        self.fast_span = 64.0
        self.slow_len = 960
        self.slow_span = 1880.0
        self.smooth_len = 37
        self.smooth_span = 28.0

    @staticmethod
    def _demean(df: pd.DataFrame) -> pd.DataFrame:
        return df.sub(df.mean(axis=1), axis=0).fillna(0.0)

    @staticmethod
    def _robust_tanh(df: pd.DataFrame) -> pd.DataFrame:
        med = df.median(axis=1)
        mad = (df.sub(med, axis=0)).abs().median(axis=1).replace(0.0, np.nan)
        z = df.sub(med, axis=0).div(1.4826 * mad, axis=0).fillna(0.0)
        return np.tanh(0.71 * z)

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).values.reshape(-1, 1)
        return ((r - 0.5 * (n + 1.0)) / (0.5 * np.maximum(n - 1.0, 1.0))).fillna(0.0)

    @staticmethod
    def _causal_exp_fir(df: pd.DataFrame, win_len: int, span: float) -> pd.DataFrame:
        """Finite-window causal exponential filter: preserves EWM responsiveness
        while guaranteeing exact invariance under row padding."""
        alpha = 2.0 / (span + 1.0)
        weights = (1.0 - alpha) ** np.arange(win_len - 1, -1, -1, dtype=np.float64)
        weights /= weights.sum()
        arr = df.values
        n_rows, n_cols = arr.shape
        out = np.zeros_like(arr, dtype=np.float64)
        for c in range(n_cols):
            col = arr[:, c]
            conv = np.convolve(col, weights, mode="full")[:n_rows]
            # Normalize early rows (< win_len) by partial weight sum
            if n_rows > 1:
                k_max = min(n_rows, win_len - 1)
                if k_max > 2:
                    cum_w = np.cumsum(weights[::-1])[:k_max]
                    conv[:k_max] /= cum_w
            out[:, c] = conv
        return pd.DataFrame(out, index=df.index, columns=df.columns)

    def _design(self, features: pd.DataFrame):
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        tickers = sorted(g[1].columns, key=lambda c: int(c.split(".")[-1]))

        t = {i: self._robust_tanh(g[i][tickers]) for i in range(1, 7)}
        r = {i: self._csrank(g[i][tickers]) for i in range(1, 7)}

        energy = (t[1].abs() + t[3].abs() + t[4].abs()) / 6.0
        rat_24 = self._csrank((t[2] - t[4]) / (0.5 + energy))
        rat_31 = self._csrank((t[3] - t[1]) / (0.5 + energy))
        rat_42 = self._csrank((t[4] - t[2]) / (0.5 + energy))

        geom_246 = np.sign(t[2] - t[4]) * np.sqrt((t[2] - t[4]).abs() * r[6].abs())
        geom_315 = np.sign(t[3] - t[1]) * np.sqrt((t[3] - t[1]).abs() * r[5].abs())

        s24 = self._csrank(g[2][tickers] - g[4][tickers])
        s12 = self._csrank(g[1][tickers] - g[2][tickers])

        blocks = [
            rat_24,
            rat_31,
            rat_42,
            geom_246,
            geom_315,
            s24,
            s12,
            (r[2] - r[3]) * r[6],
            (r[2] - r[4]) * r[5],
            t[5] * t[6],
            t[2] * t[6],
            r[6] - r[5],
            t[6],
        ]

        X = np.hstack([self._demean(b).values.reshape(-1, 1) for b in blocks])
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        return X, tickers, rat_24.index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._design(features)
        y = target[tickers].values.reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X_ok, y_ok = X[ok], y[ok]

        self.lgb_models = []
        for s in self.seeds:
            est = lgb.LGBMRegressor(**dict(self.lgb_params, random_state=s))
            est.fit(X_ok, y_ok)
            self.lgb_models.append(est)

        self.feat_mean = X_ok.mean(axis=0, keepdims=True)
        self.feat_std = np.where(X_ok.std(axis=0, keepdims=True) < 1e-8, 1.0, X_ok.std(axis=0, keepdims=True))
        X_norm = (X_ok - self.feat_mean) / self.feat_std
        self.huber_model = HuberRegressor(alpha=1500.0, epsilon=1.35, max_iter=200, fit_intercept=False)
        self.huber_model.fit(X_norm, y_ok)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, tickers, index = self._design(features)
        orig_cols = list(features["Feature.1"].columns)
        n_tickers = len(tickers)

        if len(index) == 0:
            return pd.DataFrame(0.0, index=index, columns=orig_cols)

        raw_lgb = np.mean([m.predict(X) for m in self.lgb_models], axis=0)
        X_norm = (X - self.feat_mean) / self.feat_std
        raw_hub = self.huber_model.predict(X_norm)

        df_lgb = self._demean(pd.DataFrame(raw_lgb.reshape(-1, n_tickers), index=index, columns=tickers))
        df_hub = self._demean(pd.DataFrame(raw_hub.reshape(-1, n_tickers), index=index, columns=tickers))

        z_lgb = df_lgb.div(df_lgb.std(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0)
        z_hub = df_hub.div(df_hub.std(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0)
        pred = 0.67 * z_lgb + 0.33 * z_hub

        # Causal finite-horizon exponential filtering (preserves EWM phase + row-pad invariance)
        fast = self._causal_exp_fir(pred, self.fast_len, self.fast_span)
        slow = self._causal_exp_fir(fast.shift(1).fillna(0.0), self.slow_len, self.slow_span)
        signal = self._demean(fast - slow)

        # Cross-sectional unit scaling + conviction power
        scale = signal.std(axis=1).replace(0.0, np.nan)
        z = signal.div(scale, axis=0).fillna(0.0).clip(-3.0, 3.0)
        target_pos = self._demean(np.sign(z) * (z.abs() ** 1.35))

        # Bounded causal exponential smoothing for 5bp turnover control without step-jump turnover
        out = self._causal_exp_fir(target_pos, self.smooth_len, self.smooth_span)[orig_cols].astype(np.float64)
        return self._demean(out)
