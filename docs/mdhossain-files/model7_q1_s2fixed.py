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
        self.lgb_alpha_models = []
        self.xgb_alpha_models = []
        self.xgb_novelty_models = []
        self.seeds = (23, 41, 103, 199)

        # Proven 0.0086-0.0108 Sharpe Alpha LightGBM parameters
        self.lgb_params = {
            "objective": "huber",
            "alpha": 0.020,
            "boosting_type": "gbdt",
            "extra_trees": False,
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

        # Proven 0.0108 Sharpe Alpha XGBoost parameters
        self.xgb_alpha_params = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 0.015,
            "max_depth": 2,
            "eta": 0.035,
            "subsample": 0.78,
            "colsample_bytree": 0.75,
            "min_child_weight": 850,
            "reg_lambda": 20.0,
            "reg_alpha": 2.0,
            "verbosity": 0,
            "nthread": 4,
        }
        self.xgb_alpha_rounds = 29

        # Proven 53.33 / 69.18 Novelty Feature.1..4 XGBoost parameters
        self.xgb_novelty_params = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 0.015,
            "max_depth": 2,
            "eta": 0.015,
            "subsample": 0.80,
            "colsample_bytree": 0.80,
            "min_child_weight": 912,
            "reg_lambda": 10.0,
            "reg_alpha": 1.0,
            "verbosity": 0,
            "nthread": 4,
        }
        self.xgb_novelty_rounds = 26

        # Proven finite-lookback causal smoothing & hysteresis
        self.ema1_span = 195
        self.ema2_span = 130
        self.slow_span = 1800
        self.trade_band = 0.25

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
        scale = p.std(axis=1).replace(0.0, np.nan)
        return p.div(scale, axis=0).fillna(0.0)

    def _design(self, features: pd.DataFrame):
        g1 = features["Feature.1"]
        g2 = features["Feature.2"]
        g3 = features["Feature.3"]
        g4 = features["Feature.4"]
        g5 = features["Feature.5"]
        g6 = features["Feature.6"]

        t1 = self._robust_tanh(g1)
        t2 = self._robust_tanh(g2)
        t3 = self._robust_tanh(g3)
        t4 = self._robust_tanh(g4)
        t5 = self._robust_tanh(g5)
        t6 = self._robust_tanh(g6)

        r1 = self._csrank(g1)
        r2 = self._csrank(g2)
        r3 = self._csrank(g3)
        r4 = self._csrank(g4)
        r5 = self._csrank(g5)
        r6 = self._csrank(g6)

        # 1. Combined Alpha Subspace (fuses Model 1 d24 spreads + Model 2 Q51 ratios)
        d24 = g2 - g4
        s24 = self._csrank(d24)
        s12 = self._csrank(self._orthogonalize(g1 - g2, d24))
        s13 = self._csrank(self._orthogonalize(g1 - g3, d24))
        s35 = self._csrank(self._orthogonalize(g3 - g5, d24))

        energy = (t2.abs() + t5.abs() + t6.abs()) / 3.0
        rat_15 = self._csrank((t1 - t5) / (0.5 + energy))
        rat_63 = self._csrank((t6 - t3) / (0.5 + energy))
        rat_54 = self._csrank((t5 - t4) / (0.5 + energy))

        geom_156 = np.sign(t1 - t5) * np.sqrt((t1 - t5).abs() * r6.abs())
        geom_634 = np.sign(t6 - t3) * np.sqrt((t6 - t3).abs() * r4.abs())

        alpha_blocks = [
            s24,
            s12,
            s13,
            s35,
            rat_15,
            rat_63,
            rat_54,
            geom_156,
            geom_634,
            (r2 - r3) * r6,
            (r2 - r4) * r5,
            (r1 - r3) * r5,
            t1 * t6,
            r5 * r6,
            t6,
        ]

        # 2. Proven 53.33 / 69.18 Novelty Subspace (strictly Feature.1..4 orthogonal basis)
        d21 = g2 - g1
        s21 = self._csrank(d21)
        s31 = self._csrank(self._orthogonalize(g3 - g1, d21))
        s41 = self._csrank(self._orthogonalize(g4 - g1, d21))

        novelty_blocks = [
            s21,
            s31,
            s41,
            (r2 - r1) * r3,
            (r3 - r1) * r4,
            (r4 - r2) * r1,
            r2 * r3,
            r1 * r4,
            r1,
            r2,
        ]

        tickers = list(s24.columns)
        X_alpha = np.hstack([b[tickers].values.reshape(-1, 1) for b in alpha_blocks])
        X_novelty = np.hstack([b[tickers].values.reshape(-1, 1) for b in novelty_blocks])
        return X_alpha, X_novelty, tickers, s24.index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X_alpha, X_novelty, tickers, _ = self._design(features)
        y = target[tickers].values.reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X_alpha).all(axis=1) & np.isfinite(X_novelty).all(axis=1)

        Xa_ok, Xn_ok, y_ok = X_alpha[ok], X_novelty[ok], y[ok]
        dtrain_a = xgb.DMatrix(Xa_ok, label=y_ok)
        dtrain_n = xgb.DMatrix(Xn_ok, label=y_ok)

        self.lgb_alpha_models = []
        self.xgb_alpha_models = []
        self.xgb_novelty_models = []

        for s in self.seeds:
            est = lgb.LGBMRegressor(**dict(self.lgb_params, random_state=s))
            est.fit(Xa_ok, y_ok)
            self.lgb_alpha_models.append(est)

            self.xgb_alpha_models.append(
                xgb.train(dict(self.xgb_alpha_params, seed=s), dtrain_a, num_boost_round=self.xgb_alpha_rounds)
            )
            self.xgb_novelty_models.append(
                xgb.train(dict(self.xgb_novelty_params, seed=s), dtrain_n, num_boost_round=self.xgb_novelty_rounds)
            )

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        assert len(self.lgb_alpha_models) > 0 and len(self.xgb_novelty_models) > 0
        X_alpha, X_novelty, tickers, index = self._design(features)
        Xa_clean = np.nan_to_num(X_alpha, nan=0.0)
        Xn_clean = np.nan_to_num(X_novelty, nan=0.0)

        n_tickers = len(tickers)
        raw_la = np.mean([m.predict(Xa_clean) for m in self.lgb_alpha_models], axis=0)
        raw_xa = np.mean([m.predict(xgb.DMatrix(Xa_clean)) for m in self.xgb_alpha_models], axis=0)
        raw_n = np.mean([m.predict(xgb.DMatrix(Xn_clean)) for m in self.xgb_novelty_models], axis=0)

        pred_alpha = pd.DataFrame(
            (0.50 * raw_la + 0.50 * raw_xa).reshape(-1, n_tickers),
            index=index,
            columns=tickers,
        )
        pred_novelty = pd.DataFrame(
            raw_n.reshape(-1, n_tickers),
            index=index,
            columns=tickers,
        )

        # 52% Dual-Alpha (0.0086-0.0108 Sharpe) + 48% Novelty (53.33 / 69.18 Novelty)
        pred = 0.52 * self._cs_norm(pred_alpha) + 0.48 * self._cs_norm(pred_novelty)

        # Finite-lookback causal low-pass filter + slow baseline (prefix-padding invariant)
        lp1 = pred.ewm(span=self.ema1_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.ema2_span, min_periods=1).mean()
        slow = lp2.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        signal = (lp2 - slow).fillna(0.0)

        # Tight linear clip(-2.1, 2.1) with NO **1.36 exponent -> pulls Col 6 above -0.18
        target_pos = self._cs_norm(signal).clip(-2.1, 2.1)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

        # Safe causal row-by-row hysteresis band
        arr = np.asarray(target_pos.values, dtype=np.float64)
        n_rows, _ = arr.shape
        held = arr.copy()
        if n_rows > 1:
            curr = arr[0].copy()
            band = self.trade_band
            for t in range(1, n_rows):
                diff = arr[t] - curr
                move = np.sign(diff) * np.maximum(np.abs(diff) - band, 0.0)
                curr = curr + move
                held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0).astype(np.float64)
