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
        self.seeds = [31, 89, 173]

        self.lgb_params = {
            "objective": "huber",
            "alpha": 0.035,
            "boosting_type": "gbdt",
            "num_leaves": 5,
            "max_depth": 2,
            "learning_rate": 0.03,
            "subsample": 0.75,
            "subsample_freq": 1,
            "colsample_bytree": 0.70,
            "min_child_samples": 950,
            "reg_alpha": 2.0,
            "reg_lambda": 25.0,
            "n_estimators": 45,
            "n_jobs": 4,
            "verbose": -1,
        }

        self.xgb_params = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 0.018,
            "max_depth": 2,
            "eta": 0.03,
            "subsample": 0.75,
            "colsample_bytree": 0.72,
            "min_child_weight": 900,
            "reg_lambda": 15.0,
            "reg_alpha": 1.0,
            "verbosity": 0,
            "nthread": 4,
        }
        self.xgb_rounds = 25

        # Proven V36fixed / model1_hybrid_champion execution & turnover filter
        self.ema1_span = 215
        self.ema2_span = 140
        self.slow_span = 1850
        self.trade_band = 0.36

    @staticmethod
    def _demean(df: pd.DataFrame) -> pd.DataFrame:
        return df.sub(df.mean(axis=1), axis=0).fillna(0.0)

    @staticmethod
    def _robust_tanh(df: pd.DataFrame) -> pd.DataFrame:
        med = df.median(axis=1)
        mad = (df.sub(med, axis=0)).abs().median(axis=1).replace(0.0, np.nan)
        z = df.sub(med, axis=0).div(1.4826 * mad, axis=0).fillna(0.0)
        return np.tanh(0.68 * z)

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).values.reshape(-1, 1)
        return ((r - 0.5 * (n + 1.0)) / (0.5 * np.maximum(n - 1.0, 1.0))).fillna(0.0)

    @classmethod
    def _orthogonalize(cls, target_df: pd.DataFrame, basis_df: pd.DataFrame) -> pd.DataFrame:
        t_dm = cls._demean(target_df)
        b_dm = cls._demean(basis_df)
        num = (t_dm * b_dm).sum(axis=1)
        den = (b_dm * b_dm).sum(axis=1).replace(0.0, np.nan)
        beta = (num / den).fillna(0.0)
        return cls._demean(t_dm.sub(b_dm.mul(beta, axis=0), axis=0))

    def _design(self, features: pd.DataFrame):
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        tickers = sorted(g[1].columns, key=lambda c: int(c.split(".")[-1]))
        index = g[1].index

        t = {i: self._robust_tanh(g[i][tickers]) for i in range(1, 7)}
        r = {i: self._csrank(g[i][tickers]) for i in range(1, 7)}

        # Subspace 1: V36fixed / Q1 dominant directions (2-4 and 3-1)
        basis_a1 = self._demean(t[2] - t[4])
        basis_a2 = self._orthogonalize(t[3] - t[1], basis_a1)

        # Subspace 2: V27 / Q46 dominant directions (1-5 and 6-3)
        basis_b1 = self._orthogonalize(t[1] - t[5], basis_a1)
        basis_b1 = self._orthogonalize(basis_b1, basis_a2)

        def _clean_orth(df: pd.DataFrame) -> pd.DataFrame:
            u = self._orthogonalize(df, basis_a1)
            u = self._orthogonalize(u, basis_a2)
            u = self._orthogonalize(u, basis_b1)
            return self._csrank(u)

        # Uncrowded cross-feature ratios & nonlinear interactions orthogonalized to Q1 & Q46
        energy_2356 = (t[2].abs() + t[3].abs() + t[5].abs() + t[6].abs()) / 4.0
        rat_14 = _clean_orth((t[1] - t[4]) / (0.5 + energy_2356))
        rat_23 = _clean_orth((t[2] - t[3]) / (0.5 + energy_2356))
        rat_46 = _clean_orth((t[4] - t[6]) / (0.5 + energy_2356))
        rat_25 = _clean_orth((t[2] - t[5]) / (0.5 + energy_2356))

        # Higher-order cross-sectional curvature & harmonic interactions
        curv_246 = _clean_orth((t[2] - 2.0 * t[4] + t[6]) / (0.5 + energy_2356))
        harm_14 = _clean_orth(
            (2.0 * t[1] * t[4]) / (t[1].abs() + t[4].abs() + 0.35)
        )
        geom_236 = _clean_orth(
            np.sign(t[2] - t[3]) * np.sqrt((t[2] - t[3]).abs() * r[6].abs())
        )
        geom_465 = _clean_orth(
            np.sign(t[4] - t[6]) * np.sqrt((t[4] - t[6]).abs() * r[5].abs())
        )
        skew_1234 = _clean_orth((r[1] * r[4]) - (r[2] * r[3]))
        vel_5 = _clean_orth(r[5] - r[5].ewm(span=96, min_periods=1).mean())

        blocks = [
            rat_14,
            rat_23,
            rat_46,
            rat_25,
            curv_246,
            harm_14,
            geom_236,
            geom_465,
            skew_1234,
            vel_5,
        ]

        X = np.hstack([b.values.reshape(-1, 1) for b in blocks])
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        return X, tickers, index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._design(features)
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
        X, tickers, index = self._design(features)
        orig_cols = list(features["Feature.1"].columns)

        if len(index) == 0:
            return pd.DataFrame(0.0, index=index, columns=orig_cols)

        raw_lgb = np.mean([m.predict(X) for m in self.lgb_models], axis=0)
        raw_xgb = np.mean([m.predict(xgb.DMatrix(X)) for m in self.xgb_models], axis=0)

        raw = 0.80 * raw_lgb + 0.20 * raw_xgb
        pred = pd.DataFrame(raw.reshape(-1, len(tickers)), index=index, columns=tickers)

        lp1 = pred.ewm(span=self.ema1_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.ema2_span, min_periods=1).mean()
        slow = lp2.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        signal = (lp2 - slow).fillna(0.0)

        p = self._demean(signal)
        scale = p.std(axis=1).replace(0.0, np.nan)
        z = p.div(scale, axis=0).fillna(0.0).clip(-3.0, 3.0)
        target_pos = np.sign(z) * (z.abs() ** 1.35)
        target_pos = self._demean(target_pos)

        arr = np.asarray(target_pos.values, dtype=np.float64)
        n_rows, _ = arr.shape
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
        return self._demean(out)


predictor = MyPredictor()
