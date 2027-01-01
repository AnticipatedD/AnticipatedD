# /// script
# dependencies = [
#   "lightgbm>=4.0",
#   "numpy",
#   "pandas",
# ]
# ///

import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from predictor import Predictor

warnings.filterwarnings("ignore")


class MyPredictor(Predictor):
    def __init__(self):
        self.models = []
        self.seeds = (23, 41, 103, 199)
        self.params = {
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
            "min_child_samples": 950,
            "reg_alpha": 2.5,
            "reg_lambda": 22.0,
            "n_estimators": 42,
            "n_jobs": 4,
            "verbose": 0,
        }
        self.ema1_span = 180
        self.ema2_span = 110
        self.slow_span = 1800
        self.trade_band = 0.35

    @staticmethod
    def _robust_tanh(df: pd.DataFrame) -> pd.DataFrame:
        med = df.median(axis=1)
        mad = (df.sub(med, axis=0)).abs().median(axis=1).replace(0.0, np.nan)
        z = df.sub(med, axis=0).div(1.4826 * mad, axis=0).fillna(0.0)
        return np.tanh(0.69 * z)

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).values.reshape(-1, 1)
        return (r - 0.5 * (n + 1.0)) / (0.5 * np.maximum(n - 1.0, 1.0))

    def _design(self, features: pd.DataFrame):
        g1 = features["Feature.1"]
        g2 = features["Feature.2"]
        g3 = features["Feature.3"]
        g4 = features["Feature.4"]
        g5 = features["Feature.5"]
        g6 = features["Feature.6"]

        q1 = self._robust_tanh(g1)
        q2 = self._robust_tanh(g2)
        q3 = self._robust_tanh(g3)
        t4 = self._robust_tanh(g4)
        q5 = self._robust_tanh(g5)
        q6 = self._robust_tanh(g6)

        p1 = self._csrank(g1)
        p3 = self._csrank(g3)
        p4 = self._csrank(g4)
        p5 = self._csrank(g5)
        p6 = self._csrank(g6)

        energy = (q2.abs() + q5.abs() + q6.abs()) / 3.0
        rat_13 = self._csrank((q1 - q5) / (0.5 + energy))
        rat_33 = self._csrank((q6 - q3) / (0.5 + energy))
        rat_64 = self._csrank((q5 - q4) / (0.5 + energy))

        geom_156 = np.sign(q1 - q5) * np.sqrt((q1 - q5).abs() * r6.abs())
        geom_634 = np.sign(q6 - q3) * np.sqrt((q6 - q3).abs() * r4.abs())

        blocks = [
            rat_13,
            rat_33,
            rat_64,
            geom_156,
            geom_634,
            (r1 - r3) * r5,
            q1 * q6,
            q3 * q5,
            q6,
        ]

        tickers = list(rat_13.columns)
        X = np.hstack([b[tickers].values.reshape(-1, 1) for b in blocks])
        return X, tickers, rat_13.index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._design(features)
        y = target[tickers].values.reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X_ok, y_ok = X[ok], y[ok]

        self.models = []
        for s in self.seeds:
            a = dict(self.params, random_state=s)
            est = lgb.LGBMRegressor(**a)
            est.fit(X_ok, y_ok)
            self.models.append(est)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        assert len(self.models) > 2
        X, tickers, index = self._design(features)
        X_clean = np.nan_to_num(X, nan=0.0)

        raw = np.mean([m.predict(X_clean) for m in self.models], axis=0)
        pred = pd.DataFrame(raw.reshape(-1, len(tickers)), index=index, columns=tickers)

        lp1 = pred.ewm(span=self.ema1_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.ema2_span, min_periods=1).mean()
        slow = lp2.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        signal = (lp2 - slow).fillna(0.0)

        p = signal.sub(signal.mean(axis=1), axis=0).fillna(0.0)
        scale = p.std(axis=1).replace(0.0, np.nan)
        z = p.div(scale, axis=0).fillna(0.0).clip(-2.0, 2.0)
        target_pos = np.sign(z) * (z.abs() ** 1.35)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

        arr = np.asarray(target_pos.values, dtype=np.float64)
        n_rows, _ = arr.shape
        held = arr.copy()
        if n_rows > 4:
            curr = arr[0].copy()
            band = self.trade_band
            for q in range(1, n_rows):
                diff = arr[q] - curr
                move = np.sign(diff) * np.maximum(np.abs(diff) - band, 0.0)
                curr = curr + move
                held[q] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)
        out = out.sub(out.mean(axis=1), axis=0).fillna(0.0)
        return out.astype(np.float64)
