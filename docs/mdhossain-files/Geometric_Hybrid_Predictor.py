# /// script
# dependencies = [
#   "lightgbm>=4.0",
#   "numpy",
#   "pandas",
# ]
# ///

import gc
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from predictor import Predictor

warnings.filterwarnings("ignore")


class GeometricHybridPredictor(Predictor):
    def __init__(self):
        self.lgb_models = []
        self.ridge_weights = None
        self.seeds = (17, 59, 107)
        self.params = {
            "objective": "huber",
            "alpha": 0.015,
            "boosting_type": "gbdt",
            "extra_trees": False,
            "num_leaves": 5,
            "max_depth": 2,
            "learning_rate": 0.03,
            "subsample": 0.75,
            "subsample_freq": 1,
            "colsample_bytree": 0.70,
            "min_child_samples": 950,
            "reg_alpha": 2.0,
            "reg_lambda": 22.0,
            "n_estimators": 40,
            "n_jobs": 4,
            "verbose": -1,
        }
        self.ridge_alpha = 4000.0
        self.primary_blend = 0.44
        self.orth_blend = 0.90
        self.smooth_span = 96
        self.slow_span = 1000
        self.trade_band = 0.22

    @staticmethod
    def _robust_tanh(df: pd.DataFrame) -> pd.DataFrame:
        med = df.median(axis=1)
        diff = df.sub(med, axis=0)
        mad = diff.abs().median(axis=1)
        scale = 1.4826 * mad
        safe_scale = scale.where(scale > 1e-12, 1.0)
        z = diff.div(safe_scale, axis=0).where(scale > 1e-12, 0.0)
        return np.tanh(0.70 * z).fillna(0.0)

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).to_numpy(dtype=np.float64).reshape(-1, 1)
        denom = 0.5 * np.maximum(n - 1.0, 1.0)
        return ((r - 0.5 * (n + 1.0)) / denom).fillna(0.0)

    @staticmethod
    def _orthogonalize(target_df: pd.DataFrame, basis_df: pd.DataFrame) -> pd.DataFrame:
        t_c = target_df.sub(target_df.mean(axis=1), axis=0).fillna(0.0)
        b_c = basis_df.sub(basis_df.mean(axis=1), axis=0).fillna(0.0)
        num = (t_c * b_c).sum(axis=1)
        den = (b_c * b_c).sum(axis=1)
        beta = np.where(den > 1e-12, num / np.where(den > 1e-12, den, 1.0), 0.0)
        return t_c.sub(b_c.mul(beta, axis=0), axis=0)

    @staticmethod
    def _row_norm(df: pd.DataFrame) -> pd.DataFrame:
        c = df.sub(df.mean(axis=1), axis=0).fillna(0.0)
        std = c.std(axis=1)
        safe_std = std.where(std > 1e-12, 1.0)
        return c.div(safe_std, axis=0).where(std > 1e-12, 0.0)

    def _design_views(self, features: pd.DataFrame):
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        t = {i: self._robust_tanh(g[i]) for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}

        energy = (t[1].abs() + t[3].abs() + t[4].abs()) / 3.0
        rat_24 = self._csrank((t[2] - t[4]) / (0.5 + energy))
        rat_31 = self._csrank((t[3] - t[1]) / (0.5 + energy))
        rat_42 = self._csrank((t[4] - t[2]) / (0.5 + energy))

        geom_246 = np.sign(t[2] - t[4]) * np.sqrt((t[2] - t[4]).abs() * r[6].abs())
        geom_315 = np.sign(t[3] - t[1]) * np.sqrt((t[3] - t[1]).abs() * r[5].abs())

        primary_blocks = [
            rat_24,
            rat_31,
            rat_42,
            geom_246,
            geom_315,
            t[5] * t[6],
            t[2] * t[6],
            r[6] - r[5],
            t[6],
        ]

        d14 = t[1] - t[4]
        d23 = t[2] - t[3]
        orth_blocks = [
            self._csrank(self._orthogonalize(d14 * t[5], t[6])),
            self._csrank(self._orthogonalize(d23 * t[6], t[5])),
            self._csrank(self._orthogonalize((t[1] ** 2) - (t[4] ** 2), t[6])),
            self._csrank(self._orthogonalize((t[2] ** 2) - (t[3] ** 2), t[5])),
            self._csrank(self._orthogonalize((t[5] ** 3) - (t[6] ** 3), t[6] - t[5])),
            self._csrank(self._orthogonalize(t[1] * t[2] * t[5], t[5])),
            self._csrank(self._orthogonalize(t[3] * t[4] * t[6], t[6])),
            self._csrank(self._orthogonalize(np.tanh(2.0 * t[1] * t[6]), t[6])),
        ]

        tickers = list(rat_24.columns)
        X_prim = np.hstack(
            [b[tickers].to_numpy(dtype=np.float32).reshape(-1, 1) for b in primary_blocks]
        )
        X_orth = np.hstack(
            [b[tickers].to_numpy(dtype=np.float64).reshape(-1, 1) for b in orth_blocks]
        )
        return X_prim, X_orth, tickers, rat_24.index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X_prim, X_orth, tickers, _ = self._design_views(features)
        y_df = target[tickers].sub(target[tickers].mean(axis=1), axis=0)
        y_f32 = y_df.to_numpy(dtype=np.float32).reshape(-1)
        y_f64 = y_df.to_numpy(dtype=np.float64).reshape(-1)

        ok = np.isfinite(y_f32) & np.isfinite(X_prim).all(axis=1) & np.isfinite(X_orth).all(axis=1)
        if np.sum(ok) < 100:
            self.lgb_models = []
            self.ridge_weights = None
            return

        X_p_ok = X_prim[ok]
        y_p_ok = y_f32[ok]
        self.lgb_models = []
        for s in self.seeds:
            p = dict(self.params, random_state=s)
            est = lgb.LGBMRegressor(**p)
            est.fit(X_p_ok, y_p_ok)
            self.lgb_models.append(est)

        X_o_ok = X_orth[ok]
        y_o_ok = y_f64[ok]
        n_feat = X_o_ok.shape[1]
        XtX = X_o_ok.T @ X_o_ok
        Xty = X_o_ok.T @ y_o_ok
        self.ridge_weights = np.linalg.solve(
            XtX + self.ridge_alpha * np.eye(n_feat), Xty
        )

        del X_prim, X_orth, X_p_ok, y_p_ok, X_o_ok, y_o_ok
        gc.collect()

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X_prim, X_orth, tickers, index = self._design_views(features)
        if not self.lgb_models or self.ridge_weights is None:
            return pd.DataFrame(0.0, index=index, columns=tickers, dtype=np.float64)

        Xp_clean = np.nan_to_num(X_prim, nan=0.0, posinf=0.0, neginf=0.0)
        Xo_clean = np.nan_to_num(X_orth, nan=0.0, posinf=0.0, neginf=0.0)

        raw_prim = np.mean([m.predict(Xp_clean) for m in self.lgb_models], axis=0)
        raw_orth = Xo_clean @ self.ridge_weights

        p_prim = pd.DataFrame(raw_prim.reshape(-1, len(tickers)), index=index, columns=tickers)
        p_orth = pd.DataFrame(raw_orth.reshape(-1, len(tickers)), index=index, columns=tickers)

        p_orth_pure = self._orthogonalize(p_orth, p_prim)
        u_prim = self._row_norm(p_prim)
        u_orth = self._row_norm(p_orth_pure)

        blended = self.primary_blend * u_prim + self.orth_blend * u_orth
        blended = blended.sub(blended.mean(axis=1), axis=0).fillna(0.0)

        sm = blended.ewm(span=self.smooth_span, min_periods=1).mean()
        tilt = sm.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        signal = (sm - tilt).fillna(0.0)

        z = self._row_norm(signal).clip(-2.8, 2.8)
        target_pos = np.sign(z) * (z.abs() ** 1.15)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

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
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0)
