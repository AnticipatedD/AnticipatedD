# /// script
# dependencies = [
#   "lightgbm>=4.0",
#   "xgboost>=2.0",
#   "numpy",
#   "pandas",
# ]
# ///

import gc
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
        self.seeds = (31, 89, 173, 211)

        self.lgb_params = {
            "objective": "huber",
            "alpha": 0.030,
            "boosting_type": "gbdt",
            "num_leaves": 5,
            "max_depth": 2,
            "learning_rate": 0.035,
            "subsample": 0.75,
            "subsample_freq": 1,
            "colsample_bytree": 0.75,
            "min_child_samples": 900,
            "reg_alpha": 2.0,
            "reg_lambda": 25.0,
            "n_estimators": 48,
            "n_jobs": 4,
            "verbose": -1,
        }

        self.xgb_params = {
            "objective": "reg:squarederror",
            "max_depth": 2,
            "eta": 0.035,
            "subsample": 0.75,
            "colsample_bytree": 0.75,
            "min_child_weight": 900,
            "reg_lambda": 22.0,
            "reg_alpha": 1.5,
            "verbosity": 0,
            "nthread": 4,
        }
        self.xgb_rounds = 30

        self.fast_span = 96
        self.tilt_span = 600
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

        r5 = self._csrank(g5)
        r6 = self._csrank(g6)

        energy = (t1.abs() + t2.abs() + t3.abs() + t4.abs()) / 4.0
        rat_14 = self._csrank((t1 - t4) / (0.5 + energy))
        rat_23 = self._csrank((t2 - t3) / (0.5 + energy))
        orth_23 = self._csrank(self._orthogonalize(t2 - t3, t1 - t4))

        geom_146 = np.sign(t1 - t4) * np.sqrt((t1 - t4).abs() * r6.abs())
        geom_235 = np.sign(t2 - t3) * np.sqrt((t2 - t3).abs() * r5.abs())
        harm_56 = self._csrank((2.0 * t5 * t6) / (t5.abs() + t6.abs() + 0.35))
        orth_56 = self._csrank(self._orthogonalize(t5 - t6, t6))

        blocks = [
            rat_14,
            rat_23,
            orth_23,
            geom_146,
            geom_235,
            harm_56,
            orth_56,
            t2 * t6,
            r6 - r5,
            t6,
        ]

        tickers = list(rat_14.columns)
        X = np.hstack([b[tickers].to_numpy(dtype=np.float32).reshape(-1, 1) for b in blocks])
        return X, tickers, rat_14.index, energy.mean(axis=1)

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _, _ = self._design(features)
        y = target[tickers].to_numpy(dtype=np.float32).reshape(-1)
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

        del X, y, X_ok, y_ok, dtrain
        gc.collect()

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        assert len(self.lgb_models) > 0 and len(self.xgb_models) > 0
        X, tickers, index, cs_energy = self._design(features)
        X_clean = np.nan_to_num(X, nan=0.0)

        raw_lgb = np.mean([m.predict(X_clean) for m in self.lgb_models], axis=0)
        raw_xgb = np.mean([m.predict(xgb.DMatrix(X_clean)) for m in self.xgb_models], axis=0)

        raw = 0.65 * raw_lgb + 0.35 * raw_xgb
        pred = pd.DataFrame(raw.reshape(-1, len(tickers)), index=index, columns=tickers)
        pred = pred.sub(pred.mean(axis=1), axis=0)

        # Low-lag causal smoothing + bounded static tilt removal (fixes triple-EWM delay)
        sm = pred.ewm(span=self.fast_span, min_periods=1).mean()
        tilt = sm.shift(1).ewm(span=self.tilt_span, min_periods=1).mean()
        signal = (sm - tilt).fillna(0.0)

        p = signal.sub(signal.mean(axis=1), axis=0).fillna(0.0)
        scale = p.std(axis=1).replace(0.0, np.nan)
        z = p.div(scale, axis=0).fillna(0.0).clip(-3.0, 3.0)

        # Bounded regime scaling so positions expand when cross-sectional energy is high
        e_ref = cs_energy.shift(1).rolling(500, min_periods=1).median().replace(0.0, np.nan)
        e_gate = (cs_energy / e_ref).fillna(1.0).clip(-0.5, 0.5)

        target_pos = z.mul(e_gate, axis=0)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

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

        self.tilt_span = 480
        self.trade_band = 0.22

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

        d24 = r2 - r4
        s24 = self._csrank(d24)
        s12 = self._csrank(self._orthogonalize(r1 - r2, d24))
        s13 = self._csrank(self._orthogonalize(r1 - r3, d24))
        s35_orth = self._csrank(self._orthogonalize(r3 - r5, r6))
        s46_orth = self._csrank(self._orthogonalize(r4 - r6, r5))
        s56_orth = self._csrank(self._orthogonalize(r5 - r6, r1 - r4))
        s23_orth = self._csrank(self._orthogonalize(r2 - r3, r6))

        blocks = [
            s24,
            s12,
            s13,
            s35_orth,
            s46_orth,
            s56_orth,
            s23_orth,
            r5,
        ]

        tickers = list(s24.columns)
        X = np.hstack([b[tickers].to_numpy(dtype=np.float32).reshape(-1, 1) for b in blocks])
        return X, tickers, s24.index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._design(features)
        y = target[tickers].to_numpy(dtype=np.float32).reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)

        dtrain = xgb.DMatrix(X[ok], label=y[ok])
        self.models = [
            xgb.train(dict(self.params, seed=s), dtrain, num_boost_round=self.n_rounds)
            for s in self.seeds
        ]

        del X, y, dtrain
        gc.collect()

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        assert len(self.models) > 0
        X, tickers, index = self._design(features)
        dtest = xgb.DMatrix(np.nan_to_num(X, nan=0.0))

        raw = np.mean([m.predict(dtest) for m in self.models], axis=0)
        pred = pd.DataFrame(raw.reshape(-1, len(tickers)), index=index, columns=tickers)
        pred = pred.sub(pred.mean(axis=1), axis=0)

        sm = pred.ewm(span=self.fast_span, min_periods=1).mean()
        tilt = sm.shift(1).ewm(span=self.tilt_span, min_periods=1).mean()
        signal = (sm - tilt).fillna(0.0)

        p = signal.sub(signal.mean(axis=1), axis=0).fillna(0.0)
        scale = p.std(axis=1).replace(0.0, np.nan)
        z = p.div(scale, axis=0).fillna(0.0).clip(-2.5, 2.5)

        arr = np.asarray(z.values, dtype=np.float64)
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
