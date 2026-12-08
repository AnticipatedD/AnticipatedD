# /// script
# dependencies = [
#   "lightgbm>=4.0",
#   "xgboost>=3.2.0",
#   "numpy",
#   "pandas",
# ]
# ///

import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from predictor import Predictor

warnings.filterwarnings("ignore")


class MyPredictor(Predictor):
    def __init__(self):
        self.lgb_models = []
        self.xgb_models = []
        self.seeds = (17, 59, 113, 181)

        self.lgb_params = {
            "objective": "huber",
            "alpha": 0.018,
            "boosting_type": "gbdt",
            "num_leaves": 4,
            "max_depth": 2,
            "learning_rate": 0.028,
            "subsample": 0.72,
            "subsample_freq": 1,
            "colsample_bytree": 0.72,
            "min_child_samples": 950,
            "reg_alpha": 2.5,
            "reg_lambda": 25.0,
            "n_estimators": 36,
            "n_jobs": 4,
            "verbose": -1,
        }

        self.xgb_params = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 0.018,
            "max_depth": 2,
            "eta": 0.032,
            "subsample": 0.70,
            "colsample_bytree": 0.68,
            "min_child_weight": 950,
            "reg_lambda": 25.0,
            "reg_alpha": 2.5,
            "verbosity": 0,
            "nthread": 4,
        }
        self.xgb_rounds = 27

        self.ema1_span = 260
        self.ema2_span = 180
        self.slow_span = 2200
        self.trade_band = 0.28

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).to_numpy(dtype=np.float64).reshape(-1, 1)
        denom = 0.5 * np.maximum(n - 1.0, 1.0)
        return ((r - 0.5 * (n + 1.0)) / denom).fillna(0.0)

    @staticmethod
    def _robust_tanh(df: pd.DataFrame) -> pd.DataFrame:
        med = df.median(axis=1)
        mad = (df.sub(med, axis=0)).abs().median(axis=1)
        scale = 1.4826 * mad
        safe_scale = scale.where(scale > 1e-12, 1.0)
        z = df.sub(med, axis=0).div(safe_scale, axis=0).where(scale > 1e-12, 0.0)
        return np.tanh(0.70 * z).fillna(0.0)

    def _design(self, features: pd.DataFrame):
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}
        t = {i: self._robust_tanh(g[i]) for i in range(1, 7)}

        # Untapped cross-sectional butterfly, curvature, and copula-tail features
        # Avoids F2-F4 rank spread anchor and F6 momentum anchor
        bfly_235 = self._csrank(g[2] + g[5] - 2.0 * g[3])
        bfly_145 = self._csrank(g[1] + g[4] - 2.0 * g[5])
        sp_34 = self._csrank(g[3] - g[4])
        sp_13 = self._csrank(g[1] - g[3])

        # Signed quadratic tail ranks (captures extreme cross-sectional outliers)
        tail_3 = np.sign(r[3]) * (r[3] ** 2)
        tail_4 = np.sign(r[4]) * (r[4] ** 2)
        tail_5 = np.sign(r[5]) * (r[5] ** 2)

        blocks = [
            bfly_235,
            bfly_145,
            sp_34,
            sp_13,
            tail_3,
            tail_4,
            tail_5,
            r[3] * r[4],
            r[4] * r[5],
            r[1] * r[4],
            (t[3] - t[4]) * t[5],
            (t[1] - t[3]) * t[4],
        ]

        tickers = list(r[1].columns)
        X = np.hstack(
            [b[tickers].to_numpy(dtype=np.float64).reshape(-1, 1) for b in blocks]
        )
        return X, tickers, r[1].index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._design(features)
        y = target[tickers].clip(-3.5, 3.5).to_numpy(dtype=np.float64).reshape(-1)

        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        if np.sum(ok) < 500:
            self.lgb_models = []
            self.xgb_models = []
            return

        X_tr = np.asarray(X[ok], dtype=np.float64)
        y_tr = np.asarray(y[ok], dtype=np.float64)

        self.lgb_models = []
        self.xgb_models = []
        dtrain = xgb.DMatrix(X_tr, label=y_tr)

        for s in self.seeds:
            m_lgb = lgb.LGBMRegressor(**dict(self.lgb_params, random_state=s))
            m_lgb.fit(X_tr, y_tr)
            self.lgb_models.append(m_lgb)

            m_xgb = xgb.train(
                dict(self.xgb_params, seed=s),
                dtrain,
                num_boost_round=self.xgb_rounds,
            )
            self.xgb_models.append(m_xgb)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, tickers, index = self._design(features)
        if not self.lgb_models or not self.xgb_models:
            return pd.DataFrame(0.0, index=index, columns=tickers, dtype=np.float64)

        X_clean = np.asarray(np.nan_to_num(X, nan=0.0), dtype=np.float64)
        dtest = xgb.DMatrix(X_clean)

        p_lgb = np.mean([m.predict(X_clean) for m in self.lgb_models], axis=0)
        p_xgb = np.mean([m.predict(dtest) for m in self.xgb_models], axis=0)
        raw = 0.50 * p_lgb + 0.50 * p_xgb

        pred = pd.DataFrame(raw.reshape(-1, len(tickers)), index=index, columns=tickers)
        pred = pred.sub(pred.mean(axis=1), axis=0).fillna(0.0)

        # Causal two-stage low-pass filter + slow static tilt removal
        lp1 = pred.ewm(span=self.ema1_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.ema2_span, min_periods=1).mean()
        tilt = lp2.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        sig = (lp2 - tilt).fillna(0.0)

        # Cross-sectional unit-variance normalization + moderate conviction power
        p = sig.sub(sig.mean(axis=1), axis=0).fillna(0.0)
        std = p.std(axis=1)
        safe_std = std.where(std > 1e-12, 1.0)
        z = p.div(safe_std, axis=0).where(std > 1e-12, 0.0).clip(-3.0, 3.0)
        target_pos = np.sign(z) * (z.abs() ** 1.35)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

        # Causal hysteresis trade band to protect net Sharpe against 5 bps fees
        arr = np.asarray(target_pos.values, dtype=np.float64)
        held = arr.copy()
        if len(arr) > 1:
            curr = arr[0].copy()
            band = self.trade_band
            for t in range(1, len(arr)):
                diff = arr[t] - curr
                curr = curr + np.sign(diff) * np.maximum(np.abs(diff) - band, 0.0)
                held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0)
