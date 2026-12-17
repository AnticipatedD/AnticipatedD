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
        self.seeds = (19, 67)
        self.params = {
            "objective": "huber",
            "alpha": 0.015,
            "boosting_type": "gbdt",
            "extra_trees": True,
            "num_leaves": 4,
            "max_depth": 2,
            "learning_rate": 0.035,
            "subsample": 0.80,
            "subsample_freq": 1,
            "colsample_bytree": 0.70,
            "min_child_samples": 830,
            "reg_alpha": 5.0,
            "reg_lambda": 22.0,
            "n_estimators": 32,
            "n_jobs": 4,
            "verbose": -1,
        }
        self.ema1_span = 180
        self.ema2_span = 120
        self.slow_span = 1800
        self.trade_band = 0.28

    @staticmethod
    def _demean(df: pd.DataFrame) -> pd.DataFrame:
        return df.sub(df.mean(axis=1), axis=0).fillna(0.0)

    @staticmethod
    def _robust_tanh(df: pd.DataFrame) -> pd.DataFrame:
        med = df.median(axis=1)
        mad = (df.sub(med, axis=0)).abs().median(axis=1).replace(0.0, np.nan)
        z = df.sub(med, axis=0).div(1.4826 * mad, axis=0).fillna(0.0)
        return np.tanh(0.67 * z)

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).values.reshape(-1, 1)
        return ((r - 0.5 * (n + 1.0)) / (0.5 * np.maximum(n - 1.0, 1.0))).fillna(0.0)

    @classmethod
    def _orthogonalize(cls, target_df: pd.DataFrame, basis_df: pd.DataFrame) -> pd.DataFrame:
        t_dm = cls._demean(target_df)
        b_dm = cls._demean(basis_df)
        valid = target_df.notna() & basis_df.notna()
        b_masked = b_dm.where(valid, 0.0)
        num = (t_dm.where(valid, 0.0) * b_masked).sum(axis=1)
        den = (b_masked * b_masked).sum(axis=1).replace(0.0, np.nan)
        beta = (num / den).fillna(0.0)
        return cls._demean(t_dm.sub(b_dm.mul(beta, axis=0), axis=0))

    def _blocks(self, features: pd.DataFrame):
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        t_feat = {i: self._robust_tanh(g[i]) for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}

        q1_basis = self._demean(
            self._csrank(g[2] - g[4])
            + 0.7 * self._csrank(self._orthogonalize(g[1] - g[2], g[2] - g[4]))
            + 0.6 * r[5]
            + 0.6 * r[6]
        )

        energy = (t_feat[1].abs() + t_feat[3].abs() + t_feat[4].abs()) / 3.0
        rat_24 = self._csrank((t_feat[2] - t_feat[4]) / (0.5 + energy))
        rat_31 = self._csrank((t_feat[3] - t_feat[1]) / (0.5 + energy))
        rat_42 = self._csrank((t_feat[4] - t_feat[2]) / (0.5 + energy))

        geom_246 = np.sign(t_feat[2] - t_feat[4]) * np.sqrt(
            (t_feat[2] - t_feat[4]).abs() * r[6].abs()
        )
        geom_315 = np.sign(t_feat[3] - t_feat[1]) * np.sqrt(
            (t_feat[3] - t_feat[1]).abs() * r[5].abs()
        )

        blocks = {
            "rat_24": self._orthogonalize(rat_24, q1_basis),
            "rat_31": self._orthogonalize(rat_31, q1_basis),
            "rat_42": self._orthogonalize(rat_42, q1_basis),
            "geom_246": self._orthogonalize(geom_246, q1_basis),
            "geom_315": self._orthogonalize(geom_315, q1_basis),
            "t56": self._demean(t_feat[5] * t_feat[6]),
            "t26": self._demean(t_feat[2] * t_feat[6]),
            "r65": self._demean(r[6] - r[5]),
        }

        tickers = sorted(rat_24.columns, key=lambda c: int(c.split(".")[-1]))
        X = np.hstack([b[tickers].values.reshape(-1, 1) for b in blocks.values()])
        return X, q1_basis[tickers], tickers, rat_24.index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, _, tickers, _ = self._blocks(features)
        y = target[tickers].values.reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X_ok, y_ok = X[ok], y[ok]

        self.models = []
        for s in self.seeds:
            p = dict(self.params, random_state=s)
            est = lgb.LGBMRegressor(**p)
            est.fit(X_ok, y_ok)
            self.models.append(est)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        assert len(self.models) >= 1
        X, q1_basis, tickers, index = self._blocks(features)
        orig_cols = list(features["Feature.1"].columns)
        X_clean = np.nan_to_num(X, nan=0.0)

        raw = np.mean([m.predict(X_clean) for m in self.models], axis=0)
        pred = pd.DataFrame(raw.reshape(-1, len(tickers)), index=index, columns=tickers)

        pred_orth = self._orthogonalize(pred, q1_basis)
        pred = 0.80 * pred_orth + 0.20 * self._demean(pred)

        # Bounded causal smoothing and baseline subtraction (row-shift invariant)
        lp = pred.rolling(window=self.fast_win, min_periods=1).mean()
        slow = lp.shift(1).rolling(window=self.slow_win, min_periods=1).mean()
        signal = (lp - slow).fillna(0.0)

        # Bounded causal removal of static per-ticker tilt
        tilt = signal.shift(1).rolling(window=self.tilt_win, min_periods=1).mean()
        signal = (signal - tilt).fillna(0.0)

        # Cross-sectional unit-variance scaling + conviction power
        p = self._demean(signal)
        scale = p.std(axis=1).replace(0.0, np.nan)
        z = p.div(scale, axis=0).fillna(0.0).clip(-3.0, 3.0)
        target_pos = np.sign(z) * (z.abs() ** 1.40)
        target_pos = self._demean(target_pos)

        # Stateless soft-threshold deadzone + bounded smoothing for 5bp turnover control
        shrunk = np.sign(target_pos) * np.maximum(target_pos.abs() - self.trade_band, 0.0)
        smoothed = shrunk.rolling(window=12, min_periods=1).mean()

        out = smoothed[orig_cols].astype(np.float64)
        return self._demean(out)


predictor = MyPredictor()
