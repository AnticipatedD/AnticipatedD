# /// script
# dependencies = [
#   "xgboost>=3.2.0",
#   "lightgbm>=4.0.0",
#   "scikit-learn>=1.4",
#   "numpy",
#   "pandas",
# ]
# ///

import warnings
import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from sklearn.linear_model import Ridge
from predictor import Predictor

warnings.filterwarnings("ignore")


class MyPredictor(Predictor):
    def __init__(self):
        self.xgb_models = []
        self.lgb_models = []
        self.ridge_model = None
        self.seeds = (11, 29, 53)

        self.xgb_params = {
            "objective": "reg:squarederror",
            "max_depth": 2,
            "eta": 0.04,
            "subsample": 0.75,
            "colsample_bytree": 0.75,
            "min_child_weight": 700,
            "reg_lambda": 15.0,
            "reg_alpha": 5.0,
            "verbosity": 0,
            "nthread": 4,
        }
        self.xgb_rounds = 30

        self.lgb_params = {
            "objective": "regression",
            "boosting_type": "gbdt",
            "max_depth": 2,
            "num_leaves": 3,
            "learning_rate": 0.04,
            "min_child_samples": 700,
            "subsample": 0.75,
            "subsample_freq": 1,
            "colsample_bytree": 0.75,
            "reg_alpha": 5.0,
            "reg_lambda": 15.0,
            "n_estimators": 30,
            "n_jobs": 4,
            "verbose": -1,
        }

        self.smooth_span = 160
        self.sphere_deadzone = 0.38

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).to_numpy()[:, None]
        return ((r - 0.5 * (n + 1.0)) / (0.5 * np.maximum(n - 1.0, 1.0))).fillna(0.0)

    @staticmethod
    def _l2_row(df: pd.DataFrame) -> pd.DataFrame:
        d = df.sub(df.mean(axis=1), axis=0).fillna(0.0)
        norm = np.sqrt((d * d).sum(axis=1)).replace(0.0, np.nan)
        return d.div(norm, axis=0).fillna(0.0)

    @staticmethod
    def _orth_against_basis(target_df: pd.DataFrame, basis_list: list[pd.DataFrame]) -> pd.DataFrame:
        res = target_df.sub(target_df.mean(axis=1), axis=0).fillna(0.0)
        for b in basis_list:
            denom = (b * b).sum(axis=1).replace(0.0, np.nan)
            proj = ((res * b).sum(axis=1) / denom).fillna(0.0)
            res = res.sub(b.mul(proj, axis=0), axis=0)
        return res.fillna(0.0)

    def _design(self, features: pd.DataFrame):
        orig_cols = list(features["Feature.1"].columns)
        cols = sorted(orig_cols, key=lambda c: int(c.split(".")[-1]))
        index = features["Feature.1"].index
        if len(index) == 0 or len(cols) == 0:
            return None, cols, orig_cols, index

        g = {i: features[f"Feature.{i}"][cols] for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}
        l = {i: self._l2_row(g[i]) for i in range(1, 7)}

        # Full linear occupied subspace: raw L2-normalized features + cross-sectional ranks
        lin_basis = []
        for raw_vec in [l[1], l[2], l[3], l[4], l[5], l[6], r[1], r[2], r[3], r[4], r[5], r[6]]:
            v = self._orth_against_basis(raw_vec, lin_basis)
            lin_basis.append(self._l2_row(v))

        # Contemporaneous cross-sectional regime statistics
        r_mat = np.stack([r[i].to_numpy(dtype=np.float64) for i in range(1, 7)], axis=0)
        cs_disp = self._csrank(pd.DataFrame(r_mat.std(axis=0), index=index, columns=cols))
        cs_skew = pd.DataFrame(np.mean(r_mat ** 3, axis=0), index=index, columns=cols)

        # Pure non-linear asymmetric & regime-gated interactions
        tail = {i: np.maximum(r[i] - 0.30, 0.0) - np.maximum(-r[i] - 0.30, 0.0) for i in range(1, 7)}
        raw_interactions = [
            tail[6] * (1.0 - cs_disp),
            tail[5] * cs_disp,
            tail[1] * (1.0 - cs_disp),
            tail[2] * cs_disp,
            (r[1] - r[4]) * np.abs(r[6]),
            (r[2] - r[3]) * np.abs(r[5]),
            (r[3] - r[6]) * np.abs(r[1]),
            (r[4] - r[5]) * np.abs(r[2]),
            np.sign(r[6]) * np.sqrt(np.abs(r[6] * r[1])),
            np.sign(r[5]) * np.sqrt(np.abs(r[5] * r[2])),
            np.sign(r[3] - r[4]) * np.sqrt(np.abs((r[3] - r[4]) * r[6])),
            cs_skew,
            self._csrank(g[6] / (1.0 + g[1].abs() + g[4].abs())),
            self._csrank(g[5] / (1.0 + g[2].abs() + g[3].abs())),
        ]

        # Strictly orthogonalize every input feature against the 12-vector occupied subspace
        blocks = [self._l2_row(self._orth_against_basis(feat, lin_basis)) for feat in raw_interactions]

        X = np.hstack([b[cols].to_numpy(dtype=np.float64).reshape(-1, 1) for b in blocks])
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        return X, cols, orig_cols, index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, cols, _, index = self._design(features)
        if X is None or len(index) < 50:
            return
        y = target[cols].to_numpy(dtype=np.float64).reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        if int(ok.sum()) < 100:
            return

        X_ok, y_ok = X[ok], y[ok]
        dtrain = xgb.DMatrix(X_ok, label=y_ok)
        self.xgb_models = [
            xgb.train(dict(self.xgb_params, seed=s), dtrain, num_boost_round=self.xgb_rounds)
            for s in self.seeds
        ]

        self.lgb_models = []
        for s in self.seeds:
            est = lgb.LGBMRegressor(**dict(self.lgb_params, random_state=s))
            est.fit(X_ok, y_ok)
            self.lgb_models.append(est)

        self.ridge_model = Ridge(alpha=5000.0, fit_intercept=False)
        self.ridge_model.fit(X_ok, y_ok)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, cols, orig_cols, index = self._design(features)
        n_cols = len(cols)
        if X is None or len(index) == 0 or not self.xgb_models or not self.lgb_models or self.ridge_model is None:
            return pd.DataFrame(0.0, index=index, columns=orig_cols, dtype=np.float64)

        raw_xgb = np.mean([m.predict(xgb.DMatrix(X)) for m in self.xgb_models], axis=0)
        raw_lgb = np.mean([m.predict(X) for m in self.lgb_models], axis=0)
        raw_rdg = self.ridge_model.predict(X)

        df_xgb = self._l2_row(pd.DataFrame(raw_xgb.reshape(-1, n_cols), index=index, columns=cols))
        df_lgb = self._l2_row(pd.DataFrame(raw_lgb.reshape(-1, n_cols), index=index, columns=cols))
        df_rdg = self._l2_row(pd.DataFrame(raw_rdg.reshape(-1, n_cols), index=index, columns=cols))
        pred = 0.45 * df_xgb + 0.35 * df_lgb + 0.20 * df_rdg

        # Causal EWM + expanding static-tilt removal
        smoothed = pred.ewm(span=self.smooth_span, min_periods=1).mean()
        expanding_tilt = smoothed.shift(1).expanding(min_periods=1).mean()
        detilted = (smoothed - expanding_tilt).fillna(0.0)
        target_unit = self._l2_row(detilted).to_numpy(dtype=np.float64)

        # Higher spherical deadzone to eliminate 5bp L1 turnover drag
        n_rows = target_unit.shape[0]
        held = np.zeros_like(target_unit)
        if n_rows > 0:
            curr = target_unit[0].copy()
            held[0] = curr
            tau = self.sphere_deadzone
            for t in range(1, n_rows):
                delta = target_unit[t] - curr
                dist = float(np.linalg.norm(delta))
                if dist > tau:
                    curr = curr + delta * (1.0 - tau / dist)
                    norm_c = float(np.linalg.norm(curr))
                    if norm_c > 1e-12:
                        curr = curr / norm_c
                held[t] = curr

        out = pd.DataFrame(held, index=index, columns=cols, dtype=np.float64)[orig_cols]
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0)
