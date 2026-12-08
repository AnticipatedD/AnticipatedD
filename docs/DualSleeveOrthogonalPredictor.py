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


class DualSleeveOrthogonalPredictor(Predictor):
    def __init__(self):
        self.lgb_models = []
        self.xgb_models = []
        self.seeds = (17, 53, 109, 179)

        self.lgb_params = {
            "objective": "huber",
            "alpha": 0.015,
            "boosting_type": "gbdt",
            "num_leaves": 5,
            "max_depth": 2,
            "learning_rate": 0.03,
            "subsample": 0.75,
            "subsample_freq": 1,
            "colsample_bytree": 0.70,
            "min_child_samples": 920,
            "reg_alpha": 2.0,
            "reg_lambda": 22.0,
            "n_estimators": 30,
            "n_jobs": 4,
            "verbose": -1,
        }

        self.xgb_params = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 0.015,
            "max_depth": 2,
            "eta": 0.03,
            "subsample": 0.75,
            "colsample_bytree": 0.70,
            "min_child_weight": 900,
            "reg_lambda": 22.0,
            "reg_alpha": 2.0,
            "verbosity": 0,
            "nthread": 4,
        }
        self.xgb_rounds = 30

        self.w_comp = 0.75
        self.ema1_span = 220
        self.ema2_span = 150
        self.slow_span = 2100
        self.trade_band = 0.35

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).to_numpy(dtype=np.float64).reshape(-1, 1)
        denom = 0.5 * np.maximum(n - 1.0, 1.0)
        return ((r - 0.5 * (n + 1.0)) / denom).fillna(0.0)

    def _design_sleeves(self, features: pd.DataFrame):
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}

        # Sleeve 1: Primary spread & copula basis
        s1_blocks = [
            self._csrank(g[2] - g[4]),
            self._csrank(g[1] - g[2]),
            self._csrank(g[1] - g[3]),
            (r[2] - r[3]) * r[6],
            (r[2] - r[4]) * r[5],
            (r[1] - r[4]) * r[6],
            r[5] * r[6],
            r[5],
            r[6],
        ]

        # Sleeve 2: Orthogonal complementary spread & copula basis
        s2_blocks = [
            self._csrank(g[3] - g[5]),
            self._csrank(g[4] - g[6]),
            self._csrank(g[1] - g[5]),
            self._csrank(g[2] - g[6]),
            (r[3] - r[4]) * r[1],
            (r[4] - r[5]) * r[2],
            (r[3] - r[6]) * r[1],
            r[1] * r[4],
            r[3] * r[5],
            r[3],
            r[4],
        ]

        tickers = list(r[1].columns)
        index = r[1].index
        X1 = np.hstack([b[tickers].to_numpy(dtype=np.float64).reshape(-1, 1) for b in s1_blocks])
        X2 = np.hstack([b[tickers].to_numpy(dtype=np.float64).reshape(-1, 1) for b in s2_blocks])
        return X1, X2, tickers, index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X1, X2, tickers, _ = self._design_sleeves(features)
        y = target[tickers].to_numpy(dtype=np.float64).reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X1).all(axis=1) & np.isfinite(X2).all(axis=1)
        if np.sum(ok) < 500:
            self.lgb_models = []
            self.xgb_models = []
            return

        X1_tr = np.asarray(X1[ok], dtype=np.float64)
        X2_tr = np.asarray(X2[ok], dtype=np.float64)
        y_tr = np.asarray(y[ok], dtype=np.float64)

        self.lgb_models = []
        self.xgb_models = []
        dtrain2 = xgb.DMatrix(X2_tr, label=y_tr)

        for s in self.seeds:
            m_lgb = lgb.LGBMRegressor(**dict(self.lgb_params, random_state=s))
            m_lgb.fit(X1_tr, y_tr)
            self.lgb_models.append(m_lgb)

            m_xgb = xgb.train(
                dict(self.xgb_params, seed=s),
                dtrain2,
                num_boost_round=self.xgb_rounds,
            )
            self.xgb_models.append(m_xgb)

    @staticmethod
    def _cs_zscore(df: pd.DataFrame) -> pd.DataFrame:
        c = df.sub(df.mean(axis=1), axis=0).fillna(0.0)
        sd = c.std(axis=1)
        safe_sd = sd.where(sd > 1e-12, 1.0)
        return c.div(safe_sd, axis=0).where(sd > 1e-12, 0.0)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X1, X2, tickers, index = self._design_sleeves(features)
        if not self.lgb_models or not self.xgb_models:
            return pd.DataFrame(0.0, index=index, columns=tickers, dtype=np.float64)

        X1_c = np.asarray(np.nan_to_num(X1, nan=0.0), dtype=np.float64)
        X2_c = np.asarray(np.nan_to_num(X2, nan=0.0), dtype=np.float64)
        dtest2 = xgb.DMatrix(X2_c)

        raw1 = np.mean([m.predict(X1_c) for m in self.lgb_models], axis=0)
        raw2 = np.mean([m.predict(dtest2) for m in self.xgb_models], axis=0)

        df1 = self._cs_zscore(pd.DataFrame(raw1.reshape(-1, len(tickers)), index=index, columns=tickers))
        df2 = self._cs_zscore(pd.DataFrame(raw2.reshape(-1, len(tickers)), index=index, columns=tickers))

        p_mix = (1.0 - self.w_comp) * df1 + self.w_comp * df2
        p_mix = p_mix.sub(p_mix.mean(axis=1), axis=0).fillna(0.0)

        lp1 = p_mix.ewm(span=self.ema1_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.ema2_span, min_periods=1).mean()
        tilt = lp2.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        sig = (lp2 - tilt).fillna(0.0)

        z = self._cs_zscore(sig).clip(-3.0, 3.0)
        target_pos = np.sign(z) * (z.abs() ** 1.38)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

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
