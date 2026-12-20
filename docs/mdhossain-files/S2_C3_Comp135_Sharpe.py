import warnings
import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from predictor import Predictor

warnings.filterwarnings("ignore")


class MyPredictor(Predictor):
    def __init__(self):
        self.xgb_models = []
        self.lgb_models = []
        self.seeds = (11, 39, 153)

        self.xgb_params = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 0.015,
            "max_depth": 2,
            "eta": 0.035,
            "subsample": 0.72,
            "colsample_bytree": 0.70,
            "min_child_weight": 990,
            "reg_lambda": 22.0,
            "reg_alpha": 2.5,
            "verbosity": 0,
            "nthread": 4,
        }
        self.xgb_rounds = 24

        self.lgb_params = {
            "objective": "huber",
            "alpha": 0.015,
            "boosting_type": "gbdt",
            "extra_trees": False,
            "num_leaves": 5,
            "max_depth": 2,
            "learning_rate": 0.05,
            "subsample": 0.08,
            "subsample_freq": 1,
            "colsample_bytree": 0.08,
            "min_child_samples": 528,
            "reg_alpha": 2.0,
            "reg_lambda": 15.0,
            "n_estimators": 32,
            "n_jobs": 4,
            "verbose": 0,
        }

        self.ema1_span = 180
        self.ema2_span = 110
        self.slow_span = 1800
        self.trade_band = 0.55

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
        return ((r - 0.5 * (n + 1.0)) / (0.5 * np.maximum(n - 1.0, 1.0))).fillna(0.0)

    def _design(self, features: pd.DataFrame):
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        tickers = sorted(g[1].columns, key=lambda c: int(c.split(".")[-1]))
        index = g[1].index
        if len(index) == 0 or len(tickers) == 0:
            return None, tickers, index

        t = {i: self._robust_tanh(g[i][tickers]) for i in range(1, 7)}
        r = {i: self._csrank(g[i][tickers]) for i in range(1, 7)}

        # Complementary energy denominator built on (1, 3, 5) to move away from the (2, 4, 6) city cluster
        energy_135 = (t[1].abs() + t[3].abs() + t[5].abs()) / 3.0
        rat_13 = self._csrank((t[1] - t[3]) / (0.5 + energy_135))
        rat_35 = self._csrank((t[3] - t[5]) / (0.5 + energy_135))
        rat_51 = self._csrank((t[5] - t[1]) / (0.5 + energy_135))

        # Geometric rank-tanh interactions anchored on (1, 3, 5)
        geom_135 = np.sign(t[1] - t[3]) * np.sqrt((t[1] - t[3]).abs() * r[5].abs())
        geom_351 = np.sign(t[3] - t[5]) * np.sqrt((t[3] - t[5]).abs() * r[1].abs())
        geom_513 = np.sign(t[5] - t[1]) * np.sqrt((t[5] - t[1]).abs() * r[3].abs())

        # Pure cross-sectional spreads excluding Feature.2 and Feature.4
        s13 = self._csrank(g[1][tickers] - g[3][tickers])
        s35 = self._csrank(g[3][tickers] - g[5][tickers])
        s15 = self._csrank(g[1][tickers] - g[5][tickers])

        blocks = [
            rat_13,
            rat_35,
            rat_51,
            geom_135,
            geom_351,
            geom_513,
            s13,
            s35,
            s15,
            (r[1] - r[3]) * r[5],
            (r[3] - r[5]) * r[1],
            t[1] * t[5],
            t[3] * t[5],
            r[5] - r[3],
            t[5],
        ]

        X = np.hstack([b.values.reshape(-1, 1) for b in blocks])
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        return X, tickers, index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, index = self._design(features)
        if X is None or len(index) < 50:
            return
        y = target[tickers].values.reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        if int(ok.sum()) < 5:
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
        X, tickers, index = self._design(features)
        orig_cols = list(features["Feature.1"].columns)
        n_tickers = len(tickers)

        if X is None or len(index) == 0 or len(self.xgb_models) == 0 or len(self.lgb_models) == 0:
            return pd.DataFrame(0.0, index=index, columns=orig_cols, dtype=np.float64)

        raw_xgb = np.mean([m.predict(xgb.DMatrix(X)) for m in self.xgb_models], axis=0)
        raw_lgb = np.mean([m.predict(X) for m in self.lgb_models], axis=0)

        df_xgb = pd.DataFrame(raw_xgb.reshape(-1, n_tickers), index=index, columns=tickers)
        df_lgb = pd.DataFrame(raw_lgb.reshape(-1, n_tickers), index=index, columns=tickers)

        z_xgb = df_xgb.sub(df_xgb.mean(axis=1), axis=0).div(
            df_xgb.std(axis=1).replace(0.0, np.nan), axis=0
        ).fillna(0.0)
        z_lgb = df_lgb.sub(df_lgb.mean(axis=1), axis=0).div(
            df_lgb.std(axis=1).replace(0.0, np.nan), axis=0
        ).fillna(0.0)
        pred = 0.70 * z_xgb + 0.30 * z_lgb

        lp1 = pred.ewm(span=self.ema1_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.ema2_span, min_periods=1).mean()
        slow = lp2.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        signal = (lp2 - slow).fillna(0.0)

        p = signal.sub(signal.mean(axis=1), axis=0).fillna(0.0)
        scale = p.abs().mean(axis=1).replace(0.0, np.nan)
        z = p.div(scale, axis=0).fillna(0.0).clip(-2.0, 2.0)
        target_pos = z.sub(z.mean(axis=1), axis=0).fillna(0.0)

        arr = np.asarray(target_pos.values, dtype=np.float64)
        n_rows, _ = arr.shape
        held = np.zeros_like(arr)
        if n_rows > 0:
            curr = arr[0].copy()
            held[0] = curr
            band = self.trade_band
            for t in range(1, n_rows):
                diff = arr[t] - curr
                move = np.sign(diff) * np.maximum(np.abs(diff) - band, 0.0)
                curr = curr + move
                held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)[orig_cols]
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0)
