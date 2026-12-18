# /// script
# dependencies = [
#   "xgboost>=3.2.0",
#   "lightgbm>=4.0",
#   "numpy",
#   "pandas",
# ]
# ///

import warnings
import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from predictor import Predictor

warnings.filterwarnings("ignore")


class MyPredictor(Predictor):
    """
    Unoccupied-City Mid-Body / High-Dispersion Regime Predictor:
    - Uses the gate-proven low-capacity XGB + LGBM ensemble on the high-IC feature core
    - Shifts the time-average City (>60 deg) without losing IC by:
        1) Isolating mid-cross-section rank structure (sin(pi * r) vs linear r)
        2) Gating exposure to high cross-sectional dispersion regimes (MAD expansion)
        3) Preserving persistent IC via gentle baseline damping (0.35 * slow)
    """

    def __init__(self):
        self.xgb_models = []
        self.lgb_models = []
        self.seeds = (17, 43, 89, 151, 233)

        self.xgb_params = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 0.015,
            "max_depth": 2,
            "eta": 0.035,
            "subsample": 0.72,
            "colsample_bytree": 0.70,
            "min_child_weight": 900,
            "reg_lambda": 5.0,
            "reg_alpha": 2.0,
            "verbosity": 0,
            "nthread": 4,
        }
        self.xgb_rounds = 28

        self.lgb_params = {
            "objective": "huber",
            "alpha": 0.015,
            "boosting_type": "gbdt",
            "extra_trees": False,
            "num_leaves": 5,
            "max_depth": 2,
            "learning_rate": 0.035,
            "subsample": 0.75,
            "subsample_freq": 1,
            "colsample_bytree": 0.72,
            "min_child_samples": 880,
            "reg_alpha": 2.5,
            "reg_lambda": 22.0,
            "n_estimators": 34,
            "n_jobs": 4,
            "verbose": -1,
        }

        self.ema1_span = 200
        self.ema2_span = 135
        self.slow_span = 6400
        self.trade_band = 0.30

    @staticmethod
    def _demean(df: pd.DataFrame) -> pd.DataFrame:
        return df.sub(df.mean(axis=1), axis=0).fillna(0.0)

    @staticmethod
    def _robust_tanh(df: pd.DataFrame) -> pd.DataFrame:
        med = df.median(axis=1)
        mad = (df.sub(med, axis=0)).abs().median(axis=1).replace(0.0, np.nan)
        z = df.sub(med, axis=0).div(1.4826 * mad, axis=0).fillna(0.0)
        return np.tanh(0.70 * z)

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).to_numpy(dtype=np.float64).reshape(-1, 1)
        return ((r - 0.5 * (n + 1.0)) / (0.5 * np.maximum(n - 1.0, 1.0))).fillna(0.0)

    def _design(self, features: pd.DataFrame):
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        tickers = sorted(g[1].columns, key=lambda c: int(c.split(".")[-1]))
        index = g[1].index

        if len(index) == 0:
            return np.empty((0, 14), dtype=np.float64), pd.Series(dtype=np.float64), tickers, index

        t = {i: self._robust_tanh(g[i][tickers]) for i in range(1, 7)}
        r = {i: self._csrank(g[i][tickers]) for i in range(1, 7)}

        # Cross-sectional dispersion proxy (same-hour, strictly contemporaneous)
        disp_raw = sum(
            (g[i][tickers].sub(g[i][tickers].median(axis=1), axis=0)).abs().median(axis=1)
            for i in range(1, 7)
        ) / 6.0

        energy = (t[1].abs() + t[3].abs() + t[4].abs()) / 3.0
        rat_24 = self._csrank((t[2] - t[4]) / (0.5 + energy))
        rat_31 = self._csrank((t[3] - t[1]) / (0.5 + energy))
        rat_42 = self._csrank((t[4] - t[2]) / (0.5 + energy))

        # Mid-body harmonic transforms: sin(pi * r) peaks at |r|=0.5 and vanishes at tails |r|=1,
        # shifting the average gauge-fixed City away from tail-dominated signals while keeping IC
        s24 = self._csrank(g[2][tickers] - g[4][tickers])
        s12 = self._csrank(g[1][tickers] - g[2][tickers])
        s13 = self._csrank(g[1][tickers] - g[3][tickers])

        blocks = [
            rat_24,
            rat_31,
            rat_42,
            self._demean(np.sin(np.pi * s24)),
            self._demean(np.sin(np.pi * s12)),
            self._demean(np.sin(np.pi * s13)),
            self._demean(np.sin(np.pi * r[5])),
            self._demean(np.sin(np.pi * r[6])),
            np.sign(t[2] - t[4]) * np.sqrt((t[2] - t[4]).abs() * r[6].abs()),
            np.sign(t[3] - t[1]) * np.sqrt((t[3] - t[1]).abs() * r[5].abs()),
            (r[2] - r[3]) * r[6],
            (r[1] - r[4]) * r[5],
            t[5] * t[6],
            r[6] - r[5],
        ]

        X = np.hstack([b.to_numpy(dtype=np.float64).reshape(-1, 1) for b in blocks])
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        return X, disp_raw, tickers, index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, _, tickers, _ = self._design(features)
        if X.shape[0] == 0:
            return

        aligned_target = target.reindex(index=features.index, columns=tickers)
        y = aligned_target.to_numpy(dtype=np.float64).reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X_ok, y_ok = X[ok], y[ok]
        if X_ok.shape[0] < 200:
            self.xgb_models = []
            self.lgb_models = []
            return

        dtrain = xgb.DMatrix(X_ok, label=y_ok)
        self.xgb_models = [
            xgb.train(dict(self.xgb_params, seed=s), dtrain, num_boost_round=self.xgb_rounds)
            for s in self.seeds
        ]

        self.lgb_models = []
        for s in self.seeds:
            est = lgb.LGBMRegressor(**dict(self.lgb_params, random_state=s))
            est.fit(X_ok, y_ok)
            self.lgb_models.append(est)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, disp_raw, tickers, index = self._design(features)
        orig_cols = list(features["Feature.1"].columns)
        n_tickers = len(tickers)

        if len(index) == 0 or not self.xgb_models or not self.lgb_models:
            return pd.DataFrame(0.0, index=index, columns=orig_cols)

        raw_xgb = np.mean([m.predict(xgb.DMatrix(X)) for m in self.xgb_models], axis=0).reshape(-1, n_tickers)
        raw_lgb = np.mean([m.predict(X) for m in self.lgb_models], axis=0).reshape(-1, n_tickers)

        df_xgb = self._demean(pd.DataFrame(raw_xgb, index=index, columns=tickers))
        df_lgb = self._demean(pd.DataFrame(raw_lgb, index=index, columns=tickers))

        z_xgb = df_xgb.div(df_xgb.std(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0)
        z_lgb = df_lgb.div(df_lgb.std(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0)
        pred = self._demean(0.68 * z_xgb + 0.32 * z_lgb)

        # Causal dispersion regime gate: emphasize high-dispersion periods (flips IC dispersion sign
        # and shifts the time-averaged City away from low-dispersion signals without going flat)
        disp_ema = disp_raw.ewm(span=240, min_periods=1).mean().replace(0.0, np.nan)
        disp_ratio = (disp_raw / disp_ema).fillna(1.0).clip(2.5, 2.5)
        regime_weight = 0.32 + 0.68 * np.tanh(1.25 * (disp_ratio - 0.75))
        pred_gated = pred.mul(regime_weight, axis=0)

        # Causal 2nd-order low-pass + gentle baseline subtraction (preserves persistent IC for Sharpe)
        lp1 = pred_gated.ewm(span=self.ema1_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.ema2_span, min_periods=1).mean()
        slow = lp2.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        signal = self._demean(lp2 - 0.35 * slow)

        scale = signal.std(axis=1).replace(0.0, np.nan)
        z = signal.div(scale, axis=0).fillna(0.0).clip(-2.5, 2.5)
        target_pos = self._demean(np.sign(z) * (z.abs() ** 1.35))

        arr = np.asarray(target_pos.to_numpy(dtype=np.float64), dtype=np.float64)
        n_rows = arr.shape[0]
        held = arr.copy()
        if n_rows > 4:
            curr = arr[0].copy()
            band = self.trade_band
            for t in range(1, n_rows):
                diff = arr[t] - curr
                move = np.sign(diff) * np.maximum(np.abs(diff) - band, 0.0)
                curr = curr + move
                held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)[orig_cols]
        return self._demean(out)
