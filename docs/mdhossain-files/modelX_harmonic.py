import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from predictor import Predictor

warnings.filterwarnings("ignore")


class MyPredictor(Predictor):
    def __init__(self):
        self.xgb_models = []
        self.lgb_models = []
        self.seeds = (17, 53)

        self.xgb_params = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 0.018,
            "max_depth": 2,
            "eta": 0.035,
            "subsample": 0.78,
            "colsample_bytree": 0.75,
            "min_child_weight": 900,
            "reg_lambda": 22.0,
            "reg_alpha": 2.0,
            "verbosity": 0,
            "nthread": 4,
        }
        self.xgb_rounds = 28

        self.lgb_params = {
            "objective": "huber",
            "alpha": 0.015,
            "boosting_type": "gbdt",
            "num_leaves": 4,
            "max_depth": 2,
            "learning_rate": 0.035,
            "subsample": 0.75,
            "subsample_freq": 1,
            "colsample_bytree": 0.72,
            "min_child_samples": 900,
            "reg_alpha": 2.0,
            "reg_lambda": 22.0,
            "n_estimators": 40,
            "n_jobs": 4,
            "verbose": -1,
        }

        self.span = 110

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).to_numpy()[:, None]
        return ((r - 0.5 * (n + 1.0)) / (0.5 * np.maximum(n - 1.0, 1.0))).fillna(0.0)

    @staticmethod
    def _robust_tanh(df: pd.DataFrame) -> pd.DataFrame:
        med = df.median(axis=1)
        mad = (df.sub(med, axis=0)).abs().median(axis=1).replace(0.0, np.nan)
        z = df.sub(med, axis=0).div(1.4826 * mad, axis=0).fillna(0.0)
        return np.tanh(0.70 * z)

    def _design(self, features: pd.DataFrame):
        orig_cols = list(features["Feature.1"].columns)
        tickers = sorted(orig_cols, key=lambda c: int(c.split(".")[-1]))
        index = features["Feature.1"].index

        if len(index) == 0 or len(tickers) == 0:
            return None, tickers, index

        g = {i: features[f"Feature.{i}"][tickers] for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}
        t = {i: self._robust_tanh(g[i]) for i in range(1, 7)}

        energy = (t[1].abs() + t[3].abs() + t[4].abs()) / 3.0
        rat_24 = self._csrank((t[2] - t[4]) / (0.5 + energy))
        rat_31 = self._csrank((t[3] - t[1]) / (0.5 + energy))
        rat_42 = self._csrank((t[4] - t[2]) / (0.5 + energy))

        s24 = self._csrank(g[2] - g[4])
        s12 = self._csrank(g[1] - g[2])

        r_stack = np.stack([r[i].to_numpy(dtype=np.float32) for i in range(1, 7)], axis=0)
        cs_std = self._csrank(pd.DataFrame(r_stack.std(axis=0), index=index, columns=tickers))

        blocks = [
            rat_24,
            rat_31,
            rat_42,
            s24,
            s12,
            cs_std,
            (r[2] - r[3]) * r[6],
            (r[2] - r[4]) * r[5],
            t[5] * t[6],
            t[2] * t[6],
            r[6] - r[5],
            t[6],
        ]

        X = np.hstack([b.to_numpy(dtype=np.float64).reshape(-1, 1) for b in blocks])
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        return X, tickers, index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, index = self._design(features)
        if X is None or len(index) < 25:
            return

        y = target[tickers].to_numpy(dtype=np.float64).reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        if int(ok.sum()) < 50:
            return

        X_ok, y_ok = X[ok], y[ok]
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
        orig_cols = list(features["Feature.1"].columns)
        X, tickers, index = self._design(features)

        if X is None or len(self.xgb_models) == 0 or len(self.lgb_models) == 0:
            return pd.DataFrame(0.0, index=index, columns=orig_cols, dtype=np.float64)

        raw_xgb = np.mean([m.predict(xgb.DMatrix(X)) for m in self.xgb_models], axis=0)
        raw_lgb = np.mean([m.predict(X) for m in self.lgb_models], axis=0)
        raw = 0.55 * raw_xgb + 0.45 * raw_lgb

        pred = pd.DataFrame(
            raw.reshape(-1, len(tickers)),
            index=index,
            columns=tickers,
            dtype=np.float64,
        )
        pred = pred.ewm(span=self.span, min_periods=1).mean()
        expanding_mean = pred.shift(1).expanding(min_periods=1).mean()
        pred = (pred - expanding_mean).fillna(0.0)
        pred = pred.sub(pred.mean(axis=1), axis=0).fillna(0.0)
        return pred[orig_cols]
