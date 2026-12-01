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
        self.nov_models = []
        self.seeds = (23, 41, 103, 199)
        self.lgb_params = {
            "objective": "huber",
            "alpha": 0.018,
            "boosting_type": "gbdt",
            "num_leaves": 5,
            "max_depth": 2,
            "learning_rate": 0.03,
            "subsample": 0.75,
            "subsample_freq": 1,
            "colsample_bytree": 0.72,
            "min_child_samples": 950,
            "reg_alpha": 2.0,
            "reg_lambda": 22.0,
            "n_estimators": 42,
            "n_jobs": 4,
            "verbose": -1,
        }
        self.nov_params = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 0.015,
            "max_depth": 2,
            "eta": 0.01,
            "subsample": 0.80,
            "colsample_bytree": 0.80,
            "min_child_weight": 912,
            "reg_lambda": 5.0,
            "reg_alpha": 1.0,
            "verbosity": 0,
            "nthread": 4,
        }
        self.ema1_span = 200
        self.ema2_span = 130
        self.slow_span = 1800
        self.trade_band = 0.22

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

    @staticmethod
    def _cs_norm(df: pd.DataFrame) -> pd.DataFrame:
        p = df.sub(df.mean(axis=1), axis=0).fillna(0.0)
        return p.div(p.std(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0)

    def _design(self, features: pd.DataFrame):
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        t = {i: self._robust_tanh(g[i]) for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}

        energy = (t[2].abs() + t[5].abs() + t[6].abs()) / 3.0
        rat_15 = self._csrank((t[1] - t[5]) / (0.5 + energy))
        rat_63 = self._csrank((t[6] - t[3]) / (0.5 + energy))
        rat_54 = self._csrank((t[5] - t[4]) / (0.5 + energy))
        geom_156 = np.sign(t[1] - t[5]) * np.sqrt((t[1] - t[5]).abs() * r[6].abs())
        geom_634 = np.sign(t[6] - t[3]) * np.sqrt((t[6] - t[3]).abs() * r[4].abs())
        alpha_blocks = [
            rat_15,
            rat_63,
            rat_54,
            geom_156,
            geom_634,
            (r[1] - r[3]) * r[5],
            t[1] * t[6],
            t[3] * t[5],
            t[6],
        ]

        d21 = g[2] - g[1]
        nov_blocks = [
            self._csrank(d21),
            self._csrank(self._orthogonalize(g[3] - g[1], d21)),
            self._csrank(self._orthogonalize(g[4] - g[1], d21)),
            (r[2] - r[1]) * r[3],
            (r[3] - r[1]) * r[4],
            (r[4] - r[2]) * r[1],
            r[2] * r[3],
            r[1] * r[4],
            r[1],
            r[2],
        ]

        tickers = list(rat_15.columns)
        Xa = np.hstack([b[tickers].values.reshape(-1, 1) for b in alpha_blocks])
        Xn = np.hstack([b[tickers].values.reshape(-1, 1) for b in nov_blocks])
        return Xa, Xn, tickers, rat_15.index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        Xa, Xn, tickers, _ = self._design(features)
        y = target[tickers].values.reshape(-1)
        ok = np.isfinite(y) & np.isfinite(Xa).all(axis=1) & np.isfinite(Xn).all(axis=1)
        dn = xgb.DMatrix(Xn[ok], label=y[ok])
        self.lgb_models = [
            lgb.LGBMRegressor(**dict(self.lgb_params, random_state=s)).fit(Xa[ok], y[ok])
            for s in self.seeds
        ]
        self.nov_models = [
            xgb.train(dict(self.nov_params, seed=s), dn, num_boost_round=24)
            for s in self.seeds
        ]

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        Xa, Xn, tickers, index = self._design(features)
        pa = pd.DataFrame(
            np.mean([m.predict(np.nan_to_num(Xa)) for m in self.lgb_models], axis=0).reshape(-1, len(tickers)),
            index=index,
            columns=tickers,
        )
        pn = pd.DataFrame(
            np.mean([m.predict(xgb.DMatrix(np.nan_to_num(Xn))) for m in self.nov_models], axis=0).reshape(-1, len(tickers)),
            index=index,
            columns=tickers,
        )

        pred = 0.55 * self._cs_norm(pa) + 0.45 * self._cs_norm(pn)
        lp1 = pred.ewm(span=self.ema1_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.ema2_span, min_periods=1).mean()
        slow = lp2.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        signal = (lp2 - slow).fillna(0.0)

        target_pos = self._cs_norm(signal).clip(-2.0, 2.0)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

        arr = np.asarray(target_pos.values, dtype=np.float64)
        held = arr.copy()
        if arr.shape[0] > 1:
            curr = arr[0].copy()
            for t in range(1, arr.shape[0]):
                diff = arr[t] - curr
                curr = curr + np.sign(diff) * np.maximum(np.abs(diff) - self.trade_band, 0.0)
                held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0)
