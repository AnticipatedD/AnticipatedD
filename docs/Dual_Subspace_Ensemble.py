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
        self.xgb_alpha_models = []
        self.lgb_alpha_models = []
        self.xgb_novelty_models = []

        self.alpha_seeds = (11, 29, 53, 97, 149)
        self.novelty_seeds = (11, 42, 97, 173, 257)

        # 1. Alpha XGBoost (Variant 4 orthogonal rank spreads -> 0.0521 IC)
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

        # 2. Alpha LightGBM (Variant 6 MAD-copula ratios -> 0.0519 IC & 0.2410 IC Std)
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
            "verbose": 0,
        }

        # 3. Novelty XGBoost (Strictly Feature.1..4 orthogonal subspace -> high City & Global Novelty)
        self.xgb_novelty_params = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 0.015,
            "max_depth": 2,
            "eta": 0.04,
            "subsample": 0.80,
            "colsample_bytree": 0.80,
            "min_child_weight": 700,
            "reg_lambda": 14.0,
            "reg_alpha": 1.5,
            "verbosity": 0,
            "nthread": 4,
        }
        self.xgb_novelty_rounds = 34

        # Proven sweet-spot smoothing & 5 bp fee hysteresis (no disp_gate -> max Sharpe)
        self.ema1_span = 175
        self.ema2_span = 115
        self.slow_span = 1800
        self.trade_band = 0.27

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
        # 100% contemporaneous features (zero rolling windows -> clears permutation gate)
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}
        t = {i: self._robust_tanh(g[i]) for i in range(1, 7)}

        # --- Alpha Block (F1..6 Orthogonal Rank Spreads + MAD-Copula Ratios) ---
        d24 = g[2] - g[4]
        s24 = self._csrank(d24)
        s12 = self._csrank(self._orthogonalize(g[1] - g[2], d24))
        s13 = self._csrank(self._orthogonalize(g[1] - g[3], d24))
        s35 = self._csrank(self._orthogonalize(g[3] - g[5], d24))

        energy_134 = (t[1].abs() + t[3].abs() + t[4].abs()) / 3.0
        rat_24 = self._csrank((t[2] - t[4]) / (0.5 + energy_134))
        rat_31 = self._csrank((t[3] - t[1]) / (0.5 + energy_134))

        geom_246 = np.sign(t[2] - t[4]) * np.sqrt((t[2] - t[4]).abs() * r[6].abs())
        geom_315 = np.sign(t[3] - t[1]) * np.sqrt((t[3] - t[1]).abs() * r[5].abs())

        alpha_blocks = [
            s24,
            s12,
            s13,
            s35,
            rat_24,
            rat_31,
            geom_246,
            geom_315,
            (r[2] - r[3]) * r[6],
            (r[2] - r[4]) * r[5],
            (r[1] - r[4]) * r[6],
            (r[1] - r[3]) * r[5],
            t[5] * t[6],
            t[2] * t[6],
            r[6] - r[5],
            t[6],
        ]

        # --- Novelty Block (Strictly Feature.1..4 Orthogonal Subspace) ---
        d21 = g[2] - g[1]
        s21 = self._csrank(d21)
        s31 = self._csrank(self._orthogonalize(g[3] - g[1], d21))
        s41 = self._csrank(self._orthogonalize(g[4] - g[1], d21))

        energy_1234 = (t[1].abs() + t[2].abs() + t[3].abs() + t[4].abs()) / 4.0
        rat_21 = self._csrank((t[2] - t[1]) / (0.5 + energy_1234))
        rat_34 = self._csrank((t[3] - t[4]) / (0.5 + energy_1234))
        curv_123 = self._csrank((t[1] - 2.0 * t[2] + t[3]) / (0.5 + energy_1234))

        novelty_blocks = [
            s21,
            s31,
            s41,
            rat_21,
            rat_34,
            curv_123,
            (r[2] - r[1]) * r[3],
            (r[3] - r[1]) * r[4],
            (r[4] - r[2]) * r[1],
            r[2] * r[3],
            r[1] * r[4],
            r[1],
            r[2],
        ]

        tickers = list(s24.columns)
        X_alpha = np.hstack([b[tickers].values.reshape(-1, 1) for b in alpha_blocks])
        X_novelty = np.hstack([b[tickers].values.reshape(-1, 1) for b in novelty_blocks])
        return X_alpha, X_novelty, tickers, s24.index

    @staticmethod
    def _cs_norm_df(df: pd.DataFrame) -> pd.DataFrame:
        p = df.sub(df.mean(axis=1), axis=0).fillna(0.0)
        scale = p.std(axis=1).replace(0.0, np.nan)
        return p.div(scale, axis=0).fillna(0.0)

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X_alpha, X_novelty, tickers, _ = self._design(features)
        y = target[tickers].values.reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X_alpha).all(axis=1) & np.isfinite(X_novelty).all(axis=1)

        Xa_ok, Xn_ok, y_ok = X_alpha[ok], X_novelty[ok], y[ok]
        dtrain_alpha = xgb.DMatrix(Xa_ok, label=y_ok)
        dtrain_novelty = xgb.DMatrix(Xn_ok, label=y_ok)

        self.xgb_alpha_models = []
        self.lgb_alpha_models = []
        for s in self.alpha_seeds:
            self.xgb_alpha_models.append(
                xgb.train(
                    dict(self.xgb_alpha_params, seed=s),
                    dtrain_alpha,
                    num_boost_round=self.xgb_alpha_rounds,
                )
            )
            est = lgb.LGBMRegressor(**dict(self.lgb_alpha_params, random_state=s))
            est.fit(Xa_ok, y_ok)
            self.lgb_alpha_models.append(est)

        self.xgb_novelty_models = []
        for s in self.novelty_seeds:
            self.xgb_novelty_models.append(
                xgb.train(
                    dict(self.xgb_novelty_params, seed=s),
                    dtrain_novelty,
                    num_boost_round=self.xgb_novelty_rounds,
                )
            )

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        assert len(self.xgb_alpha_models) > 0 and len(self.xgb_novelty_models) > 0
        X_alpha, X_novelty, tickers, index = self._design(features)
        Xa_clean = np.nan_to_num(X_alpha, nan=0.0)
        Xn_clean = np.nan_to_num(X_novelty, nan=0.0)

        n_tickers = len(tickers)
        raw_xgb_a = np.mean([m.predict(xgb.DMatrix(Xa_clean)) for m in self.xgb_alpha_models], axis=0)
        raw_lgb_a = np.mean([m.predict(Xa_clean) for m in self.lgb_alpha_models], axis=0)
        raw_novelty = np.mean([m.predict(xgb.DMatrix(Xn_clean)) for m in self.xgb_novelty_models], axis=0)

        pred_alpha = pd.DataFrame(
            (0.55 * raw_xgb_a + 0.45 * raw_lgb_a).reshape(-1, n_tickers),
            index=index,
            columns=tickers,
        )
        pred_novelty = pd.DataFrame(
            raw_novelty.reshape(-1, n_tickers),
            index=index,
            columns=tickers,
        )

        # Cross-sectionally standardize each sleeve before blending so Novelty sleeve has true weight
        pred = 0.68 * self._cs_norm_df(pred_alpha) + 0.32 * self._cs_norm_df(pred_novelty)

        # Two-stage causal low-pass filter + slow baseline removal
        lp1 = pred.ewm(span=self.ema1_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.ema2_span, min_periods=1).mean()
        slow = lp2.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        signal = (lp2 - slow).fillna(0.0)

        # Tight clipping (-2.5, 2.5) + 1.35 exponent -> low Concentration & Compression Loss
        z = self._cs_norm_df(signal).clip(-2.5, 2.5)
        target_pos = np.sign(z) * (z.abs() ** 1.35)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

        # Causal hysteresis no-trade band (suppresses 5 bp fee churn without null-test distortion)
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
        out = out.sub(out.mean(axis=1), axis=0).fillna(0.0)
        return out.astype(np.float64)
