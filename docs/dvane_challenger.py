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
        self.nov_models = []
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

        # Novelty sleeve on Feature.1..4 orthogonal subspace using same [31, 89, 173] seeds
        self.nov_params = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 0.018,
            "max_depth": 2,
            "eta": 0.035,
            "subsample": 0.78,
            "colsample_bytree": 0.75,
            "min_child_weight": 800,
            "reg_lambda": 16.0,
            "reg_alpha": 1.5,
            "verbosity": 0,
            "nthread": 4,
        }
        self.nov_rounds = 30

        # Proven slow-horizon smoothing & hysteresis from your 0.0105 / 0.2405 run
        self.ema1_span = 210
        self.ema2_span = 140
        self.slow_span = 1800
        self.trade_band = 0.35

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

        # Proven 10-feature MAD-copula & orthogonal block from your 0.0105 / 0.2405 code
        energy = (t1.abs() + t3.abs() + t4.abs()) / 3.0
        rat_24 = self._csrank((t2 - t4) / (0.5 + energy))
        rat_31 = self._csrank((t3 - t1) / (0.5 + energy))

        orth_12 = self._csrank(self._orthogonalize(g1 - g2, g2 - g4))
        curv_123 = self._csrank((t1 - 2.0 * t2 + t3) / (0.5 + energy))

        geom_246 = np.sign(t2 - t4) * np.sqrt((t2 - t4).abs() * r6.abs())
        geom_315 = np.sign(t3 - t1) * np.sqrt((t3 - t1).abs() * r5.abs())

        alpha_blocks = [
            rat_24,
            rat_31,
            orth_12,
            curv_123,
            geom_246,
            geom_315,
            t5 * t6,
            t2 * t6,
            r6 - r5,
            t6,
        ]

        # Strictly Feature.1..4 orthogonal subspace for high City & Global Novelty
        d21 = g2 - g1
        s21 = self._csrank(d21)
        s31 = self._csrank(self._orthogonalize(g3 - g1, d21))
        s41 = self._csrank(self._orthogonalize(g4 - g1, d21))

        nov_blocks = [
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

        tickers = list(rat_24.columns)
        X_alpha = np.hstack([b[tickers].values.reshape(-1, 1) for b in alpha_blocks])
        X_nov = np.hstack([b[tickers].values.reshape(-1, 1) for b in nov_blocks])
        return X_alpha, X_nov, tickers, rat_24.index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X_alpha, X_nov, tickers, _ = self._design(features)
        y = target[tickers].values.reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X_alpha).all(axis=1) & np.isfinite(X_nov).all(axis=1)

        Xa_ok, Xn_ok, y_ok = X_alpha[ok], X_nov[ok], y[ok]
        dtrain_a = xgb.DMatrix(Xa_ok, label=y_ok)
        dtrain_n = xgb.DMatrix(Xn_ok, label=y_ok)

        self.lgb_models = []
        self.xgb_models = []
        self.nov_models = []

        for s in self.seeds:
            est = lgb.LGBMRegressor(**dict(self.lgb_params, random_state=s))
            est.fit(Xa_ok, y_ok)
            self.lgb_models.append(est)

            bst = xgb.train(
                dict(self.xgb_params, seed=s),
                dtrain_a,
                num_boost_round=self.xgb_rounds,
            )
            self.xgb_models.append(bst)

            nbst = xgb.train(
                dict(self.nov_params, seed=s),
                dtrain_n,
                num_boost_round=self.nov_rounds,
            )
            self.nov_models.append(nbst)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        assert len(self.lgb_models) > 0 and len(self.xgb_models) > 0
        X_alpha, X_nov, tickers, index = self._design(features)
        Xa_clean = np.nan_to_num(X_alpha, nan=0.0)
        Xn_clean = np.nan_to_num(X_nov, nan=0.0)

        n_tickers = len(tickers)
        raw_lgb = np.mean([m.predict(Xa_clean) for m in self.lgb_models], axis=0)
        raw_xgb = np.mean([m.predict(xgb.DMatrix(Xa_clean)) for m in self.xgb_models], axis=0)
        raw_nov = np.mean([m.predict(xgb.DMatrix(Xn_clean)) for m in self.nov_models], axis=0)

        # Proven 80% LightGBM / 20% XGBoost alpha blend
        pred_alpha = pd.DataFrame(
            (0.80 * raw_lgb + 0.20 * raw_xgb).reshape(-1, n_tickers),
            index=index,
            columns=tickers,
        )
        pred_nov = pd.DataFrame(
            raw_nov.reshape(-1, n_tickers),
            index=index,
            columns=tickers,
        )

        # 75% Proven Alpha + 25% Feature.1..4 Novelty Subspace
        pred = 0.75 * self._cs_norm(pred_alpha) + 0.25 * self._cs_norm(pred_nov)

        # Slow double-EMA band-pass to recover IC and suppress IC dispersion
        lp1 = pred.ewm(span=self.ema1_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.ema2_span, min_periods=1).mean()
        slow = lp2.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        signal = (lp2 - slow).fillna(0.0)

        p = signal.sub(signal.mean(axis=1), axis=0).fillna(0.0)
        scale = p.std(axis=1).replace(0.0, np.nan)
        z = p.div(scale, axis=0).fillna(0.0).clip(-3.0, 3.0)
        target_pos = np.sign(z) * (z.abs() ** 1.35)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

        arr = target_pos.values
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

        out = pd.DataFrame(held, index=index, columns=tickers)
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0)
