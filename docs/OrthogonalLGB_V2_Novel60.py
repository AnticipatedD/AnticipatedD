# /// script
# dependencies = [
#   "lightgbm>=4.0",
#   "numpy",
#   "pandas",
# ]
# ///

import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from predictor import Predictor

warnings.filterwarnings("ignore")


class MyPredictor(Predictor):
    def __init__(self):
        self.models = []
        self.seeds = (29, 73, 139, 197, 263)
        self.params = {
            "objective": "huber",
            "alpha": 0.015,
            "boosting_type": "gbdt",
            "extra_trees": True,
            "num_leaves": 5,
            "max_depth": 2,
            "learning_rate": 0.032,
            "subsample": 0.78,
            "subsample_freq": 1,
            "colsample_bytree": 0.72,
            "min_child_samples": 900,
            "reg_alpha": 2.2,
            "reg_lambda": 22.0,
            "n_estimators": 44,
            "n_jobs": 4,
            "verbose": -1,
        }
        self.ema1_span = 180
        self.ema2_span = 120
        self.slow_span = 1800
        self.trade_band = 0.30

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
        return ((r - 0.5 * (n + 1.0)) / (0.5 * np.maximum(n - 1.0, 1.0))).fillna(0.0)

    @staticmethod
    def _orthogonalize(target_df: pd.DataFrame, basis_df: pd.DataFrame) -> pd.DataFrame:
        num = (target_df * basis_df).sum(axis=1)
        den = (basis_df * basis_df).sum(axis=1).replace(0.0, np.nan)
        beta = (num / den).fillna(0.0)
        return target_df.sub(basis_df.mul(beta, axis=0), axis=0)

    def _design(self, features: pd.DataFrame):
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        t_feat = {i: self._robust_tanh(g[i]) for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}

        # Full subspace occupied by [★ Q18] hectictulip_s2_v12fixed.py
        s24 = self._csrank(g[2] - g[4])
        s12 = self._csrank(self._orthogonalize(g[1] - g[2], g[2] - g[4]))
        s13 = self._csrank(self._orthogonalize(g[1] - g[3], g[2] - g[4]))
        q18_basis = (s24 + 0.7 * s12 + 0.6 * s13 + 0.8 * r[5] + 0.8 * r[6]).fillna(0.0)

        # Orthogonalized nonlinear MAD-copula ratios & higher-order interactions
        energy = (t_feat[1].abs() + t_feat[3].abs() + t_feat[4].abs()) / 3.0
        rat_24 = self._csrank(self._orthogonalize((t_feat[2] - t_feat[4]) / (0.5 + energy), q18_basis))
        rat_31 = self._csrank(self._orthogonalize((t_feat[3] - t_feat[1]) / (0.5 + energy), q18_basis))
        rat_56 = self._csrank(self._orthogonalize((t_feat[5] - t_feat[6]) / (0.5 + energy), q18_basis))
        rat_34 = self._csrank(self._orthogonalize((t_feat[3] - t_feat[4]) / (0.5 + energy), q18_basis))

        # Signed geometric & cubic tail interactions (orthogonalized against Q18)
        geom_246 = self._orthogonalize(
            np.sign(t_feat[2] - t_feat[4]) * np.sqrt((t_feat[2] - t_feat[4]).abs() * r[6].abs()),
            q18_basis,
        )
        geom_315 = self._orthogonalize(
            np.sign(t_feat[3] - t_feat[1]) * np.sqrt((t_feat[3] - t_feat[1]).abs() * r[5].abs()),
            q18_basis,
        )
        cubic_16 = self._orthogonalize((r[1] ** 3) * r[6], q18_basis)
        cubic_25 = self._orthogonalize((r[2] ** 3) * r[5], q18_basis)
        prod_34 = self._orthogonalize(t_feat[3] * t_feat[4], q18_basis)

        blocks = [
            rat_24,
            rat_31,
            rat_56,
            rat_34,
            geom_246,
            geom_315,
            cubic_16,
            cubic_25,
            prod_34,
        ]

        tickers = sorted(rat_24.columns, key=lambda c: int(c.split(".")[-1]))
        X = np.hstack([b[tickers].values.reshape(-1, 1) for b in blocks])
        return X, q18_basis[tickers], tickers, rat_24.index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, _, tickers, _ = self._design(features)
        y = target[tickers].values.reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X_ok, y_ok = X[ok], y[ok]

        self.models = []
        for s in self.seeds:
            p = dict(self.params, random_state=s)
            est = lgb.LGBMRegressor(**p)
            est.fit(X_ok, y_ok)
            self.models.append(est)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        assert len(self.models) > 2
        X, q18_basis, tickers, index = self._design(features)
        orig_cols = list(features["Feature.1"].columns)
        X_clean = np.nan_to_num(X, nan=0.0)

        raw = np.mean([m.predict(X_clean) for m in self.models], axis=0)
        pred = pd.DataFrame(raw.reshape(-1, len(tickers)), index=index, columns=tickers)

        # 90% orthogonal projection against Q18's full subspace (targets >60 deg Global Novelty)
        pred_orth = self._orthogonalize(pred, q18_basis)
        pred = 0.90 * pred_orth + 0.10 * pred

        # Proven 2nd-order causal low-pass + slow baseline removal
        lp1 = pred.ewm(span=self.ema1_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.ema2_span, min_periods=1).mean()
        slow = lp2.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        signal = (lp2 - slow).fillna(0.0)

        # Cross-sectional unit-variance scaling + conviction power (1.35)
        p = signal.sub(signal.mean(axis=1), axis=0).fillna(0.0)
        scale = p.std(axis=1).replace(0.0, np.nan)
        z = p.div(scale, axis=0).fillna(0.0).clip(-2.8, 2.8)
        target_pos = np.sign(z) * (z.abs() ** 1.42)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

        # Causal hysteresis no-trade band (0.30) keeps 5bp fee drag low
        arr = np.asarray(target_pos.values, dtype=np.float64)
        n_rows = arr.shape[0]
        held = arr.copy()
        if n_rows > 2:
            curr = arr[0].copy()
            band = self.trade_band
            for t in range(1, n_rows):
                diff = arr[t] - curr
                move = np.sign(diff) * np.maximum(np.abs(diff) - band, 0.0)
                curr = curr + move
                held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)[orig_cols]
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0)
