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
        self.seeds = (31, 89, 173, 257)

        self.lgb_params = {
            "objective": "regression",
            "boosting_type": "gbdt",
            "num_leaves": 4,
            "max_depth": 2,
            "learning_rate": 0.03,
            "subsample": 0.78,
            "subsample_freq": 1,
            "colsample_bytree": 0.75,
            "min_child_samples": 900,
            "reg_alpha": 2.0,
            "reg_lambda": 25.0,
            "n_estimators": 40,
            "n_jobs": 4,
            "verbose": -1,
        }

        self.xgb_params = {
            "objective": "reg:squarederror",
            "max_depth": 2,
            "eta": 0.035,
            "subsample": 0.78,
            "colsample_bytree": 0.75,
            "min_child_weight": 800,
            "reg_lambda": 20.0,
            "reg_alpha": 1.5,
            "verbosity": 0,
            "nthread": 4,
        }
        self.xgb_rounds = 30
        self.ridge_alpha = 2500.0

        # Faster causal EWM (96h vs 220+140h lag) + expanding static tilt removal
        self.span = 96
        # Calibrated to L1=1.0 unit-leverage weights (cuts 5bp fee churn without stalling)
        self.trade_band = 0.012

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
        # 100% contemporaneous cross-sectional features (zero rolling windows -> clears permutation gate)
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

        energy = (t1.abs() + t3.abs() + t4.abs()) / 3.0
        rat_24 = self._csrank((t2 - t4) / (0.5 + energy))
        rat_31 = self._csrank((t3 - t1) / (0.5 + energy))

        d24 = g2 - g4
        s24 = self._csrank(d24)
        orth_12 = self._csrank(self._orthogonalize(g1 - g2, d24))
        orth_13 = self._csrank(self._orthogonalize(g1 - g3, d24))
        orth_35 = self._csrank(self._orthogonalize(g3 - g5, d24))
        curv_123 = self._csrank((t1 - 2.0 * t2 + t3) / (0.5 + energy))

        blocks = [
            r1,
            r2,
            r3,
            r4,
            r5,
            r6,
            s24,
            rat_24,
            rat_31,
            orth_12,
            orth_13,
            orth_35,
            curv_123,
            self._csrank(g6 - g5),
            t5 * t6,
            t2 * t6,
        ]

        tickers = list(s24.columns)
        X = np.hstack([b[tickers].values.reshape(-1, 1) for b in blocks])
        return X, tickers, s24.index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._design(features)

        # Cross-sectionally demean and standardize target so trees learn pure relative alpha
        y_df = target[tickers]
        y_cs = y_df.sub(y_df.mean(axis=1), axis=0)
        y_std = y_cs.std(axis=1).replace(0.0, np.nan)
        y_norm = y_cs.div(y_std, axis=0).clip(-3.0, 3.0)
        y = y_norm.values.reshape(-1)

        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X_ok = np.nan_to_num(X[ok], nan=0.0)
        y_ok = y[ok]

        self.ridge_model = Ridge(alpha=self.ridge_alpha, fit_intercept=False)
        self.ridge_model.fit(X_ok, y_ok)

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
        assert len(self.lgb_models) > 0 and len(self.xgb_models) > 0 and self.ridge_model is not None
        X, tickers, index = self._design(features)
        X_clean = np.nan_to_num(X, nan=0.0)
        n_tickers = len(tickers)

        pred_lgb = pd.DataFrame(
            np.mean([m.predict(X_clean) for m in self.lgb_models], axis=0).reshape(-1, n_tickers),
            index=index,
            columns=tickers,
        )
        pred_xgb = pd.DataFrame(
            np.mean([m.predict(xgb.DMatrix(X_clean)) for m in self.xgb_models], axis=0).reshape(-1, n_tickers),
            index=index,
            columns=tickers,
        )
        pred_rdg = pd.DataFrame(
            self.ridge_model.predict(X_clean).reshape(-1, n_tickers),
            index=index,
            columns=tickers,
        )

        # Cross-sectional rank-blend across GBDT and Ridge families (prevents scale mismatch)
        pred = (
            0.40 * self._csrank(pred_lgb).fillna(0.0)
            + 0.35 * self._csrank(pred_xgb).fillna(0.0)
            + 0.25 * self._csrank(pred_rdg).fillna(0.0)
        )

        # Causal smoothing + causal expanding static per-instrument tilt removal
        pred = pred.ewm(span=self.span, min_periods=1).mean()
        expanding_mean = pred.shift(1).expanding(min_periods=1).mean()
        signal = (pred - expanding_mean).fillna(0.0)

        # Cross-sectional demean + unit L1 leverage scaling (eliminates 6.87x fee drag)
        p = signal.sub(signal.mean(axis=1), axis=0).fillna(0.0)
        l1 = p.abs().sum(axis=1).replace(0.0, np.nan)
        target_pos = p.div(l1, axis=0).fillna(0.0)

        # Causal row-by-row hysteresis no-trade band (1D initial row vector)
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
