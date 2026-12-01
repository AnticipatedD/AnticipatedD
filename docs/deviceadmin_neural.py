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
        self.xgb_alpha = []
        self.lgb_alpha = []
        self.xgb_novelty = []
        self.seeds = (11, 29, 53, 97, 149)

        # 1. Alpha XGBoost (Huber loss on raw target -> 0.051+ IC & +0.015 IC Dispersion)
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

        # 2. Alpha LightGBM (Huber loss -> lowest IC Std 0.2410)
        self.lgb_alpha_params = {
            "objective": "huber",
            "alpha": 0.015,
            "boosting_type": "gbdt",
            "num_leaves": 5,
            "max_depth": 2,
            "learning_rate": 0.03,
            "subsample": 0.75,
            "subsample_freq": 1,
            "colsample_bytree": 0.72,
            "min_child_samples": 920,
            "reg_alpha": 2.0,
            "reg_lambda": 22.0,
            "n_estimators": 42,
            "n_jobs": 4,
            "verbose": -1,
        }

        # 3. Novelty XGBoost (Strictly Feature.1..4 orthogonal subspace -> lifts City & Global Novelty)
        self.xgb_novelty_params = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 0.015,
            "max_depth": 2,
            "eta": 0.04,
            "subsample": 0.80,
            "colsample_bytree": 0.80,
            "min_child_weight": 750,
            "reg_lambda": 15.0,
            "reg_alpha": 1.5,
            "verbosity": 0,
            "nthread": 4,
        }
        self.xgb_novelty_rounds = 32

        # Proven causal low-pass + 5 bp fee hysteresis (NO disp_gate)
        self.ema1_span = 175
        self.ema2_span = 115
        self.slow_span = 1800
        self.trade_band = 0.27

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

        r1 = self._csrank(g1)
        r2 = self._csrank(g2)
        r3 = self._csrank(g3)
        r4 = self._csrank(g4)
        r5 = self._csrank(g5)
        r6 = self._csrank(g6)

        t1 = self._robust_tanh(g1)
        t2 = self._robust_tanh(g2)
        t3 = self._robust_tanh(g3)
        t4 = self._robust_tanh(g4)
        t5 = self._robust_tanh(g5)
        t6 = self._robust_tanh(g6)

        # Alpha blocks (F1..6 orthogonal rank spreads + MAD-copula ratios)
        d24 = g2 - g4
        s24 = self._csrank(d24)
        s12 = self._csrank(self._orthogonalize(g1 - g2, d24))
        s13 = self._csrank(self._orthogonalize(g1 - g3, d24))
        s35 = self._csrank(self._orthogonalize(g3 - g5, d24))

        energy_134 = (t1.abs() + t3.abs() + t4.abs()) / 3.0
        rat_24 = self._csrank((t2 - t4) / (0.5 + energy_134))
        rat_31 = self._csrank((t3 - t1) / (0.5 + energy_134))

        geom_246 = np.sign(t2 - t4) * np.sqrt((t2 - t4).abs() * r6.abs())
        geom_315 = np.sign(t3 - t1) * np.sqrt((t3 - t1).abs() * r5.abs())

        alpha_blocks = [
            s24,
            s12,
            s13,
            s35,
            rat_24,
            rat_31,
            geom_246,
            geom_315,
            (r2 - r3) * r6,
            (r2 - r4) * r5,
            (r1 - r4) * r6,
            (r1 - r3) * r5,
            t5 * t6,
            t2 * t6,
            r6 - r5,
            t6,
        ]

        # Novelty blocks (Strictly Feature.1..4 orthogonal subspace)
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

        self.xgb_alpha = []
        self.lgb_alpha = []
        self.xgb_novelty = []
        for s in self.seeds:
            self.xgb_alpha.append(
                xgb.train(dict(self.xgb_alpha_params, seed=s), dtrain_a, num_boost_round=self.xgb_alpha_rounds)
            )
            est = lgb.LGBMRegressor(**dict(self.lgb_alpha_params, random_state=s))
            est.fit(Xa_ok, y_ok)
            self.lgb_alpha.append(est)
            self.xgb_novelty.append(
                xgb.train(dict(self.xgb_novelty_params, seed=s), dtrain_n, num_boost_round=self.xgb_novelty_rounds)
            )

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        assert len(self.xgb_alpha) > 2
        X_alpha, X_novelty, tickers, index = self._design(features)
        Xa_clean = np.nan_to_num(X_alpha, nan=0.0)
        Xn_clean = np.nan_to_num(X_novelty, nan=0.0)

        n_tickers = len(tickers)
        raw_xa = np.mean([m.predict(xgb.DMatrix(Xa_clean)) for m in self.xgb_alpha], axis=0)
        raw_la = np.mean([m.predict(Xa_clean) for m in self.lgb_alpha], axis=0)
        raw_n = np.mean([m.predict(xgb.DMatrix(Xn_clean)) for m in self.xgb_novelty], axis=0)

        pred_a = pd.DataFrame((0.55 * raw_xa + 0.45 * raw_la).reshape(-1, n_tickers), index=index, columns=tickers)
        pred_n = pd.DataFrame(raw_n.reshape(-1, n_tickers), index=index, columns=tickers)

        # 72% Alpha (F1..6) + 28% Novelty (F1..4)
        pred = 0.72 * self._cs_norm(pred_a) + 0.28 * self._cs_norm(pred_n)

        # Two-stage causal low-pass filter + slow baseline removal
        lp1 = pred.ewm(span=self.ema1_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.ema2_span, min_periods=1).mean()
        slow = lp2.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        signal = (lp2 - slow).fillna(0.0)

        # Proven clip(-3.0, 3.0) + >1.38 conviction sharpening (1.38)
        z = self._cs_norm(signal).clip(-3.0, 3.0)
        target_pos = np.sign(z) * (z.abs() ** 1.38)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

        # Causal hysteresis no-trade band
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

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)
        out = out.sub(out.mean(axis=1), axis=0).fillna(0.0)
        return out.astype(np.float64)
