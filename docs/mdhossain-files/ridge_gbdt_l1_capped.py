# /// script
# dependencies = [
#   "lightgbm>=4.0",
#   "numpy",
#   "pandas",
#   "scikit-learn",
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
        self.ridge = Ridge(alpha=650.0, fit_intercept=False)
        self.lgb_models = []
        self.seeds = (17, 53, 109, 181, 257)
        self.lgb_params = {
            "objective": "huber",
            "alpha": 0.015,
            "boosting_type": "gbdt",
            "extra_trees": False,
            "num_leaves": 5,
            "max_depth": 2,
            "learning_rate": 0.03,
            "subsample": 0.78,
            "subsample_freq": 1,
            "colsample_bytree": 0.75,
            "min_child_samples": 920,
            "reg_alpha": 2.0,
            "reg_lambda": 22.0,
            "n_estimators": 42,
            "n_jobs": 4,
            "verbose": -1,
        }
        self.ema1_span = 185
        self.ema2_span = 120
        self.slow_span = 1850
        self.trade_band = 0.032  # Scaled to L1-normalized weights (sum(|w|) <= 1.0)

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).values.reshape(-1, 1)
        return ((r - 0.5 * (n + 1.0)) / (0.5 * np.maximum(n - 1.0, 1.0))).fillna(0.0)

    @staticmethod
    def _winsor_z(df: pd.DataFrame) -> pd.DataFrame:
        mean = df.mean(axis=1)
        std = df.std(axis=1).replace(0.0, np.nan)
        return df.sub(mean, axis=0).div(std, axis=0).clip(-2.5, 2.5).fillna(0.0)

    @staticmethod
    def _robust_tanh(df: pd.DataFrame) -> pd.DataFrame:
        med = df.median(axis=1)
        mad = (df.sub(med, axis=0)).abs().median(axis=1).replace(0.0, np.nan)
        z = df.sub(med, axis=0).div(1.4826 * mad, axis=0).fillna(0.0)
        return np.tanh(0.70 * z)

    def _design(self, features: pd.DataFrame):
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        tickers = sorted(g[1].columns, key=lambda c: int(c.split(".")[-1]))
        index = g[1].index

        r = {i: self._csrank(g[i][tickers]) for i in range(1, 7)}
        wz = {i: self._winsor_z(g[i][tickers]) for i in range(1, 7)}
        t = {i: self._robust_tanh(g[i][tickers]) for i in range(1, 7)}

        # Same-hour dispersion alignment for positive IC Dispersion
        cs_disp = sum(g[i][tickers].std(axis=1).fillna(0.0) for i in range(1, 7)) / 6.0

        # Peak-IC MAD-copula ratios & geometric interactions
        energy = (t[1].abs() + t[3].abs() + t[4].abs()) / 3.0
        rat_24 = self._csrank((t[2] - t[4]) / (0.5 + energy))
        rat_31 = self._csrank((t[3] - t[1]) / (0.5 + energy))
        rat_42 = self._csrank((t[4] - t[2]) / (0.5 + energy))

        geom_246 = np.sign(t[2] - t[4]) * np.sqrt((t[2] - t[4]).abs() * r[6].abs())
        geom_315 = np.sign(t[3] - t[1]) * np.sqrt((t[3] - t[1]).abs() * r[5].abs())

        blocks = [
            rat_24,
            rat_31,
            rat_42,
            geom_246,
            geom_315,
            self._csrank(g[2][tickers] - g[4][tickers]),
            self._csrank(g[1][tickers] - g[2][tickers]),
            wz[1] * r[2],
            (r[2] - r[3]) * r[6],
            t[5] * t[6],
            t[2] * t[6],
            r[6] - r[5],
            r[6],
        ]

        X = np.hstack([b.values.reshape(-1, 1) for b in blocks])
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        return X, cs_disp, tickers, index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, _, tickers, _ = self._design(features)
        y = target[tickers].values.reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X_ok, y_ok = X[ok], y[ok]

        self.ridge.fit(X_ok, y_ok)
        self.lgb_models = []
        for s in self.seeds:
            est = lgb.LGBMRegressor(**dict(self.lgb_params, random_state=s))
            est.fit(X_ok, y_ok)
            self.lgb_models.append(est)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, cs_disp, tickers, index = self._design(features)
        orig_cols = list(features["Feature.1"].columns)
        n_tickers = len(tickers)

        if len(index) == 0:
            return pd.DataFrame(0.0, index=index, columns=orig_cols)

        raw_lin = self.ridge.predict(X).reshape(-1, n_tickers)
        raw_lgb = np.mean([m.predict(X) for m in self.lgb_models], axis=0).reshape(-1, n_tickers)

        df_lin = pd.DataFrame(raw_lin, index=index, columns=tickers)
        df_lgb = pd.DataFrame(raw_lgb, index=index, columns=tickers)

        z_lin = df_lin.sub(df_lin.mean(axis=1), axis=0).div(
            df_lin.std(axis=1).replace(0.0, np.nan), axis=0
        ).fillna(0.0)
        z_lgb = df_lgb.sub(df_lgb.mean(axis=1), axis=0).div(
            df_lgb.std(axis=1).replace(0.0, np.nan), axis=0
        ).fillna(0.0)
        pred = 0.35 * z_lin + 0.65 * z_lgb

        # 1. 2-stage causal low-pass smoothing + slow drift removal
        lp1 = pred.ewm(span=self.ema1_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.ema2_span, min_periods=1).mean()
        slow = lp2.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        signal = (lp2 - slow).fillna(0.0)

        # 2. Gentle tanh squashing + dispersion alignment (from V1_1_22 + V14)
        centered = signal.sub(signal.mean(axis=1), axis=0).fillna(0.0)
        rms = np.sqrt((centered ** 2).mean(axis=1)).replace(0.0, np.nan)
        normed = np.tanh(centered.div(rms, axis=0).fillna(0.0) * 1.1)

        disp_ref = cs_disp.shift(1).expanding(min_periods=1).median().replace(0.0, np.nan)
        disp_gate = (cs_disp / disp_ref).fillna(1.0).clip(0.45, 1.35)
        gated = normed.mul(disp_gate, axis=0)

        # 3. L1-budget normalization (caps hourly 5bp L1 turnover exposure)
        gated = gated.sub(gated.mean(axis=1), axis=0).fillna(0.0)
        l1_norm = gated.abs().sum(axis=1).replace(0.0, np.nan)
        target_pos = gated.div(l1_norm, axis=0).fillna(0.0)

        # 4. Causal hysteresis deadband on L1-bounded weights
        arr = np.asarray(target_pos.values, dtype=np.float64)
        n_rows = arr.shape[0]
        held = arr.copy()
        if n_rows > 2:
            curr = arr[0].copy()
            band = self.trade_band
            for t in range(1, n_rows):
                diff = arr[t] - curr
                move = np.sign(diff) * np.maximum(np.abs(diff) - band, 0.0)
                curr = curr + move
                held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)[orig_cols]
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0)
