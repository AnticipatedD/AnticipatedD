# /// script
# dependencies = [
#   "xgboost>=2.0",
#   "scikit-learn>=1.3",
#   "numpy",
#   "pandas",
# ]
# ///

import gc
import warnings
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import Ridge
from predictor import Predictor

warnings.filterwarnings("ignore")


class MyPredictor(Predictor):
    def __init__(self):
        self.models = []
        self.ridge = None
        self.seeds = (11, 42, 97, 173, 257)
        self.params = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 0.015,
            "max_depth": 2,
            "eta": 0.03,
            "subsample": 0.80,
            "colsample_bytree": 0.80,
            "min_child_weight": 650,
            "reg_lambda": 5.0,
            "reg_alpha": 1.0,
            "verbosity": 0,
            "nthread": 4,
        }
        self.n_rounds = 35
        self.fast_span = 84
        self.tilt_span = 540
        self.trade_band = 0.20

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
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}

        cs_disp = (
            g[1].std(axis=1).fillna(0.0)
            + g[2].std(axis=1).fillna(0.0)
            + g[3].std(axis=1).fillna(0.0)
            + g[4].std(axis=1).fillna(0.0)
        ) / 4.0

        d21 = g[2] - g[1]
        s21 = self._csrank(d21)
        s31 = self._csrank(self._orthogonalize(g[3] - g[1], d21))
        s41 = self._csrank(self._orthogonalize(g[4] - g[1], d21))

        # Project out occupied directions (r1 - r4) and r6 so novelty stays >60 deg
        occ1 = r[1] - r[4]
        occ2 = r[6]
        f5_orth = self._csrank(self._orthogonalize(self._orthogonalize(r[5], occ1), occ2))
        f56_prod = self._csrank(self._orthogonalize(self._orthogonalize(r[5] * r[6], occ1), occ2))
        f5_cross = self._csrank(self._orthogonalize((r[2] - r[3]) * r[5], occ1))

        blocks = [
            s21,
            s31,
            s41,
            (r[2] - r[1]) * r[3],
            (r[3] - r[1]) * r[4],
            (r[4] - r[2]) * r[1],
            r[2] * r[3],
            r[1] * r[4],
            f5_orth,
            f56_prod,
            f5_cross,
        ]
        tickers = list(s21.columns)
        X = np.hstack([b[tickers].to_numpy(dtype=np.float32).reshape(-1, 1) for b in blocks])
        return X, tickers, s21.index, cs_disp

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _, _ = self._design(features)
        y = target[tickers].to_numpy(dtype=np.float32).reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X_ok, y_ok = X[ok], y[ok]

        dtrain = xgb.DMatrix(X_ok, label=y_ok)
        self.models = [
            xgb.train(dict(self.params, seed=s), dtrain, num_boost_round=self.n_rounds)
            for s in self.seeds
        ]

        self.ridge = Ridge(alpha=12000.0, fit_intercept=False)
        self.ridge.fit(X_ok, y_ok)

        del X, y, X_ok, y_ok, dtrain
        gc.collect()

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        assert len(self.models) > 2 and self.ridge is not None
        X, tickers, index, cs_disp = self._design(features)
        X_clean = np.nan_to_num(X, nan=0.0)

        raw_xgb = np.mean([m.predict(xgb.DMatrix(X_clean)) for m in self.models], axis=0)
        raw_lin = self.ridge.predict(X_clean)
        raw = 0.55 * raw_xgb + 0.45 * raw_lin

        pred = pd.DataFrame(raw.reshape(-1, len(tickers)), index=index, columns=tickers)
        pred = pred.sub(pred.mean(axis=1), axis=0)

        sm = pred.ewm(span=self.fast_span, min_periods=1).mean()
        tilt = sm.shift(1).ewm(span=self.tilt_span, min_periods=1).mean()
        sig = (sm - tilt).fillna(0.0)

        p = sig.sub(sig.mean(axis=1), axis=0)
        z = p.div(p.std(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0).clip(-2.5, 2.5)

        disp_ref = cs_disp.shift(1).rolling(500, min_periods=1).median().replace(0.0, np.nan)
        disp_gate = (cs_disp / disp_ref).fillna(1.0).clip(0.25, 1.15)

        target_pos = z.mul(disp_gate, axis=0)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

        arr = np.asarray(target_pos.values, dtype=np.float64)
        held = arr.copy()
        if len(arr) > 2:
            curr = arr[0].copy()
            band = self.trade_band
            for t in range(1, len(arr)):
                diff = arr[t] - curr
                curr = curr + np.sign(diff) * np.maximum(np.abs(diff) - band, 0.0)
                held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0)
