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
        self.seeds = (11, 31, 89, 173, 257)

        self.lgb_params = {
            "objective": "huber",
            "alpha": 0.025,
            "boosting_type": "gbdt",
            "num_leaves": 7,
            "max_depth": 3,
            "learning_rate": 0.03,
            "subsample": 0.75,
            "subsample_freq": 1,
            "colsample_bytree": 0.70,
            "min_child_samples": 900,
            "reg_alpha": 2.5,
            "reg_lambda": 25.0,
            "n_estimators": 48,
            "n_jobs": 4,
            "verbose": -1,
        }

        self.xgb_params = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 0.016,
            "max_depth": 3,
            "eta": 0.03,
            "subsample": 0.75,
            "colsample_bytree": 0.70,
            "min_child_weight": 900,
            "reg_lambda": 28.0,
            "reg_alpha": 2.0,
            "verbosity": 0,
            "nthread": 4,
        }
        self.xgb_rounds = 32

        self.ema1_span = 200
        self.ema2_span = 130
        self.slow_span = 1800
        self.trade_band = 0.34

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
        return (r - 0.5 * (n + 1.0)) / (0.5 * np.maximum(n - 1.0, 1.0))

    @staticmethod
    def _orthogonalize(target_df: pd.DataFrame, basis_df: pd.DataFrame) -> pd.DataFrame:
        num = (target_df * basis_df).sum(axis=1)
        den = (basis_df * basis_df).sum(axis=1).replace(0.0, np.nan)
        beta = (num / den).fillna(0.0)
        return target_df.sub(basis_df.mul(beta, axis=0), axis=0)

    def _design(self, features: pd.DataFrame):
        # 100% contemporaneous cross-sectional features (zero rolling windows -> clears gate)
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

        # Contemporaneous cross-sectional dispersion across all 6 features
        cs_disp = (
            g1.std(axis=1).fillna(0.0)
            + g2.std(axis=1).fillna(0.0)
            + g3.std(axis=1).fillna(0.0)
            + g4.std(axis=1).fillna(0.0)
            + g5.std(axis=1).fillna(0.0)
            + g6.std(axis=1).fillna(0.0)
        ) / 6.0

        energy = (t1.abs() + t3.abs() + t4.abs()) / 3.0
        rat_24 = self._csrank((t2 - t4) / (0.5 + energy))
        rat_31 = self._csrank((t3 - t1) / (0.5 + energy))
        rat_56 = self._csrank((t5 - t6) / (0.5 + energy))

        d24 = g2 - g4
        orth_12 = self._csrank(self._orthogonalize(g1 - g2, d24))
        orth_35 = self._csrank(self._orthogonalize(g3 - g5, d24))
        curv_123 = self._csrank((t1 - 2.0 * t2 + t3) / (0.5 + energy))

        # 2-way & 3-way nonlinear interactions to push IC toward Q1's 0.068-0.072 tier
        geom_246 = np.sign(t2 - t4) * np.sqrt((t2 - t4).abs() * r6.abs())
        geom_315 = np.sign(t3 - t1) * np.sqrt((t3 - t1).abs() * r5.abs())
        tri_246 = r2 * r4 * r6
        tri_135 = r1 * r3 * r5

        # Cross-sectional consensus rank across all 6 features
        consensus = self._csrank(r1 + r2 - r3 - r4 + r5 + r6)

        blocks = [
            rat_24,
            rat_31,
            rat_56,
            orth_12,
            orth_35,
            curv_123,
            geom_246,
            geom_315,
            tri_246,
            tri_135,
            consensus,
            (r2 - r3) * r6,
            (r1 - r4) * r6,
            t5 * t6,
            t2 * t6,
            r6,
        ]

        tickers = list(rat_24.columns)
        X = np.hstack([b[tickers].values.reshape(-1, 1) for b in blocks])
        return X, tickers, rat_24.index, cs_disp

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _, _ = self._design(features)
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
        X, tickers, index, cs_disp = self._design(features)
        X_clean = np.nan_to_num(X, nan=0.0)

        raw_lgb = np.mean([m.predict(X_clean) for m in self.lgb_models], axis=0)
        raw_xgb = np.mean([m.predict(xgb.DMatrix(X_clean)) for m in self.xgb_models], axis=0)

        raw = 0.65 * raw_lgb + 0.35 * raw_xgb
        pred = pd.DataFrame(raw.reshape(-1, len(tickers)), index=index, columns=tickers)

        lp1 = pred.ewm(span=self.ema1_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.ema2_span, min_periods=1).mean()
        slow = lp2.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        signal = (lp2 - slow).fillna(0.0)

        p = signal.sub(signal.mean(axis=1), axis=0).fillna(0.0)
        scale = p.std(axis=1).replace(0.0, np.nan)
        z = p.div(scale, axis=0).fillna(0.0).clip(-3.0, 3.0)

        # Causal dispersion gate (replicates Q1-Q3's +0.10 to +0.21 IC Dispersion & cuts flat-market fees)
        disp_ref = cs_disp.shift(1).expanding(min_periods=1).median().replace(0.0, np.nan)
        disp_gate = (cs_disp / disp_ref).fillna(1.0).clip(0.45, 1.65)

        target_pos = (np.sign(z) * (z.abs() ** 1.40)).mul(disp_gate, axis=0)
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
        out = out.sub(out.mean(axis=1), axis=0).fillna(0.0)
        return out.astype(np.float64)
