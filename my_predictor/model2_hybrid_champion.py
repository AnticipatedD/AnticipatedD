# /// script
# dependencies = [
#   "lightgbm>=4.0",
#   "xgboost>=2.0",
#   "scikit-learn>=1.3",
#   "numpy",
#   "pandas",
# ]
# ///

import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from sklearn.linear_model import Ridge
from predictor import Predictor

warnings.filterwarnings("ignore")


class MyPredictor(Predictor):
    def __init__(self):
        self.lgb_models = []
        self.xgb_models = []
        self.ridge_model = None
        self.seeds = (31, 89, 149, 173, 257)

        self.lgb_params = {
            "objective": "huber",
            "alpha": 0.02,
            "boosting_type": "gbdt",
            "num_leaves": 4,
            "max_depth": 2,
            "learning_rate": 0.028,
            "subsample": 0.75,
            "subsample_freq": 1,
            "colsample_bytree": 0.65,
            "min_child_samples": 1100,
            "reg_alpha": 3.0,
            "reg_lambda": 30.0,
            "n_estimators": 38,
            "n_jobs": 4,
            "verbose": -1,
        }

        self.xgb_params = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 0.015,
            "max_depth": 2,
            "eta": 0.028,
            "subsample": 0.75,
            "colsample_bytree": 0.65,
            "min_child_weight": 1050,
            "reg_lambda": 40.0,
            "reg_alpha": 2.5,
            "verbosity": 0,
            "nthread": 4,
        }
        self.xgb_rounds = 28

        self.ema1_span = 260
        self.ema2_span = 165
        self.slow_span = 2200
        self.warmup_bars = 120
        self.trade_band = 0.44

    @staticmethod
    def _robust_tanh(df: pd.DataFrame) -> pd.DataFrame:
        med = df.median(axis=1)
        mad = (df.sub(med, axis=0)).abs().median(axis=1).replace(0.0, np.nan)
        z = df.sub(med, axis=0).div(1.4826 * mad, axis=0).fillna(0.0)
        return np.tanh(0.65 * z)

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

        r1 = self._csrank(g1)
        r2 = self._csrank(g2)
        r3 = self._csrank(g3)
        r4 = self._csrank(g4)
        r5 = self._csrank(g5)
        r6 = self._csrank(g6)

        # Anchor on Feature.6 & Feature.2-Feature.4 core, then project everything else
        # into orthogonal subspaces so the model escapes crowded consensus cities
        core_basis = g2 - g4
        orth_12 = self._csrank(self._orthogonalize(g1 - g2, core_basis))
        orth_35 = self._csrank(self._orthogonalize(g3 - g5, core_basis))
        orth_61 = self._csrank(self._orthogonalize(g6 - g1, core_basis))
        orth_45 = self._csrank(self._orthogonalize(g4 - g5, g6))

        # Cross-sectional dispersion / energy regime conditioning (strictly contemporaneous)
        energy_all = (t1.abs() + t2.abs() + t3.abs() + t4.abs() + t5.abs() + t6.abs()) / 6.0
        rat_24 = self._csrank((t2 - t4) / (0.4 + energy_all))
        rat_31 = self._csrank((t3 - t1) / (0.4 + energy_all))
        rat_65 = self._csrank((t6 - t5) / (0.4 + energy_all))

        # Higher-order curvature & asymmetric tail gating
        curv_123 = self._csrank((t1 - 2.0 * t2 + t3) / (0.4 + energy_all))
        curv_456 = self._csrank((t4 - 2.0 * t5 + t6) / (0.4 + energy_all))

        geom_246 = np.sign(t2 - t4) * np.sqrt((t2 - t4).abs() * r6.abs())
        geom_315 = np.sign(t3 - t1) * np.sqrt((t3 - t1).abs() * r5.abs())

        # Conditional regime interactions: separate high-energy vs low-energy cross-sections
        hi_regime = self._csrank(energy_all)
        asym_tail = (r2 - r4) * (r6 - r1)
        tri_interact = t1 * t3 * t6

        blocks = [
            rat_24,
            rat_31,
            rat_65,
            orth_12,
            orth_35,
            orth_61,
            orth_45,
            curv_123,
            curv_456,
            geom_246,
            geom_315,
            (r1 - r3) * r5,
            asym_tail,
            tri_interact,
            (t2 - t4) * hi_regime,
            (t5 * t6) - (t1 * t4),
        ]

        tickers = list(rat_24.columns)
        X = np.hstack([b[tickers].values.reshape(-1, 1) for b in blocks])
        return X, tickers, rat_24.index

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

        self.ridge_model = Ridge(alpha=5000.0, fit_intercept=False)
        self.ridge_model.fit(X_ok, y_ok)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        assert len(self.lgb_models) > 0 and len(self.xgb_models) > 0
        X, tickers, index = self._design(features)
        X_clean = np.nan_to_num(X, nan=0.0)

        raw_lgb = np.mean([m.predict(X_clean) for m in self.lgb_models], axis=0)
        raw_xgb = np.mean([m.predict(xgb.DMatrix(X_clean)) for m in self.xgb_models], axis=0)
        raw_lin = self.ridge_model.predict(X_clean)

        # Normalize each model family cross-sectionally before blending so
        # Ridge's smooth linear subspace stabilizes tree step-function churn
        n_tickers = len(tickers)
        m_lgb = pd.DataFrame(raw_lgb.reshape(-1, n_tickers), index=index, columns=tickers)
        m_xgb = pd.DataFrame(raw_xgb.reshape(-1, n_tickers), index=index, columns=tickers)
        m_lin = pd.DataFrame(raw_lin.reshape(-1, n_tickers), index=index, columns=tickers)

        def _norm(df: pd.DataFrame) -> pd.DataFrame:
            c = df.sub(df.mean(axis=1), axis=0)
            s = c.std(axis=1).replace(0.0, np.nan)
            return c.div(s, axis=0).fillna(0.0)

        pred = 0.50 * _norm(m_lgb) + 0.30 * _norm(m_xgb) + 0.20 * _norm(m_lin)

        # Double EMA + causal slow tilt removal (strictly contemporaneous inputs -> passes permutation gate)
        lp1 = pred.ewm(span=self.ema1_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.ema2_span, min_periods=1).mean()
        slow = lp2.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        signal = (lp2 - slow).fillna(0.0)

        p = signal.sub(signal.mean(axis=1), axis=0).fillna(0.0)
        scale = p.std(axis=1).replace(0.0, np.nan)
        z = p.div(scale, axis=0).fillna(0.0).clip(-2.8, 2.8)
        target_pos = np.sign(z) * (z.abs() ** 1.25)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

        n_rows, n_cols = target_pos.shape
        # Entry ramp avoids paying full 5 bps L1 entry tax on bar 0 noisy burn-in
        ramp = np.minimum(np.arange(1, n_rows + 1, dtype=np.float64) / max(self.warmup_bars, 1), 1.0).reshape(-1, 1)
        arr = np.asarray(target_pos.values, dtype=np.float64) * ramp

        held = np.zeros_like(arr)
        curr = np.zeros(n_cols, dtype=np.float64)
        band = self.trade_band
        for t in range(n_rows):
            diff = arr[t] - curr
            move = np.sign(diff) * np.maximum(np.abs(diff) - band, 0.0)
            curr = curr + move
            held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)
        out = out.sub(out.mean(axis=1), axis=0).fillna(0.0)
        return out.astype(np.float64)
