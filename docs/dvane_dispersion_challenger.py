# /// script
# dependencies = [
#   "lightgbm>=4.0",
#   "xgboost>=2.0",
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
        self.seeds = (11, 31, 89, 173, 257)

        self.lgb_params = {
            "objective": "huber",
            "alpha": 0.022,
            "boosting_type": "gbdt",
            "num_leaves": 6,
            "max_depth": 2,
            "learning_rate": 0.03,
            "subsample": 0.75,
            "subsample_freq": 1,
            "colsample_bytree": 0.70,
            "min_child_samples": 900,
            "reg_alpha": 2.5,
            "reg_lambda": 22.0,
            "n_estimators": 40,
            "n_jobs": 4,
            "verbose": -1,
        }

        self.xgb_params = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 0.018,
            "max_depth": 2,
            "eta": 0.03,
            "subsample": 0.75,
            "colsample_bytree": 0.70,
            "min_child_weight": 940,
            "reg_lambda": 22.0,
            "reg_alpha": 2.0,
            "verbosity": 0,
            "nthread": 4,
        }
        self.xgb_rounds = 30

        # Low-lag signal filtering and dollar-neutral execution parameters
        self.fast_span = 12
        self.slow_span = 240
        self.turnover_alpha = 0.25

    @staticmethod
    def _robust_tanh(df: pd.DataFrame) -> pd.DataFrame:
        med = df.median(axis=1)
        mad = (df.sub(med, axis=0)).abs().median(axis=1).replace(0.0, np.nan)
        z = df.sub(med, axis=0).div(1.4826 * mad, axis=0).fillna(0.0)
        return np.tanh(0.70 * z)

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).values.reshape(-1, 1)
        return (r - 0.5 * (n + 1.0)) / (0.5 * np.maximum(n - 1.0, 1.0))

    @staticmethod
    def _orthogonalize(target_df: pd.DataFrame, basis_df: pd.DataFrame) -> pd.DataFrame:
        num = (target_df * basis_df).sum(axis=1)
        den = (basis_df * basis_df).sum(axis=1).replace(0.0, np.nan)
        beta = (num / den).fillna(0.0)
        return target_df.sub(basis_df.mul(beta, axis=0), axis=0)

    def _design(self, features: pd.DataFrame):
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        t = {i: self._robust_tanh(g[i]) for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}

        cs_disp = sum(g[i].std(axis=1).fillna(0.0) for i in range(1, 7)) / 6.0
        energy = (t[1].abs() + t[3].abs() + t[4].abs()) / 3.0

        rat_24 = self._csrank((t[2] - t[4]) / (0.5 + energy))
        rat_31 = self._csrank((t[3] - t[1]) / (0.5 + energy))
        rat_56 = self._csrank((t[5] - t[6]) / (0.5 + energy))

        d24 = g[2] - g[4]
        orth_12 = self._csrank(self._orthogonalize(g[1] - g[2], d24))
        orth_35 = self._csrank(self._orthogonalize(g[3] - g[5], d24))
        curv_123 = self._csrank((t[1] - 2.0 * t[2] + t[3]) / (0.5 + energy))

        geom_246 = np.sign(t[2] - t[4]) * np.sqrt((t[2] - t[4]).abs() * r[6].abs())
        geom_315 = np.sign(t[3] - t[1]) * np.sqrt((t[3] - t[1]).abs() * r[5].abs())
        tri_246 = r[2] * r[4] * r[6]
        tri_135 = r[1] * r[3] * r[5]
        consensus = self._csrank(r[1] + r[2] - r[3] - r[4] + r[5] + r[6])

        blocks = [
            rat_24,
            rat_31,
            rat_56,
            orth_12,
            orth_35,
            curv_123,
            geom_246,
            geom_315,
            tri_246,
            tri_135,
            consensus,
            (r[2] - r[3]) * r[6],
            (r[1] - r[4]) * r[6],
            t[5] * t[6],
            t[2] * t[6],
            r[6],
        ]

        tickers = list(rat_24.columns)
        X = np.hstack([b[tickers].values.reshape(-1, 1) for b in blocks])
        return X, tickers, rat_24.index, cs_disp

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _, _ = self._design(features)
        y = target[tickers].values.reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X_ok, y_ok = X[ok], y[ok]

        self.lgb_models = []
        self.xgb_models = []
        dtrain = xgb.DMatrix(X_ok, label=y_ok)

        for s in self.seeds:
            est = lgb.LGBMRegressor(**dict(self.lgb_params, random_state=s))
            est.fit(X_ok, y_ok)
            self.lgb_models.append(est)

            bst = xgb.train(
                dict(self.xgb_params, seed=s),
                dtrain,
                num_boost_round=self.xgb_rounds,
            )
            self.xgb_models.append(bst)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        assert len(self.lgb_models) > 0 and len(self.xgb_models) > 0
        X, tickers, index, _ = self._design(features)
        X_clean = np.nan_to_num(X, nan=0.0)

        raw_lgb = np.mean([m.predict(X_clean) for m in self.lgb_models], axis=0)
        raw_xgb = np.mean([m.predict(xgb.DMatrix(X_clean)) for m in self.xgb_models], axis=0)

        raw = 0.72 * raw_lgb + 0.28 * raw_xgb
        pred = pd.DataFrame(raw.reshape(-1, len(tickers)), index=index, columns=tickers)

        # Light exponential smoothing to reduce prediction jitter without destroying IC
        fast = pred.ewm(span=self.fast_span, min_periods=1).mean()
        slow = fast.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        signal = (fast - 0.5 * slow).fillna(fast)

        # Cross-sectional standardization with mild outlier clipping
        p = signal.sub(signal.mean(axis=1), axis=0).fillna(0.0)
        scale = p.std(axis=1).replace(0.0, np.nan)
        z = p.div(scale, axis=0).fillna(0.0).clip(-3.0, 3.0)

        # Sub-linear scaling to control concentration and compression loss
        target_pos = np.sign(z) * (z.abs() ** 1.40)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

        # Smooth position tracking preserves exact dollar-neutrality without re-demeaning
        out = target_pos.ewm(alpha=self.turnover_alpha, adjust=False).mean()

        # Normalize gross exposure to 1.0 per timestamp for consistent risk scaling
        gross = out.abs().sum(axis=1).replace(0.0, np.nan)
        out = out.div(gross, axis=0).fillna(0.0)

        return out.astype(np.float64)
