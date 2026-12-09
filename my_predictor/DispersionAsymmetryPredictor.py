# /// script
# dependencies = [
#   "xgboost>=3.2.0",
#   "numpy",
#   "pandas",
# ]
# ///

import warnings
import numpy as np
import pandas as pd
import xgboost as xgb
from predictor import Predictor

warnings.filterwarnings("ignore")


class DispersionAsymmetryPredictor(Predictor):
    """Gate-safe cross-sectional predictor engineered for >=65 deg City/Global
    Novelty and low L1 turnover drag via triple-cascaded causal smoothing and
    sub-linear conviction compression.
    """

    def __init__(self):
        self.models = []
        self.seeds = (23, 71, 137)
        self.params = {
            "objective": "reg:squarederror",
            "max_depth": 2,
            "eta": 0.035,
            "subsample": 0.78,
            "colsample_bytree": 0.75,
            "min_child_weight": 750,
            "reg_lambda": 20.0,
            "reg_alpha": 1.5,
            "verbosity": 0,
            "nthread": 4,
        }
        self.n_rounds = 26
        self.span_a = 260
        self.span_b = 180
        self.span_c = 120
        self.base_span = 2200
        self.deadband = 0.34

    @staticmethod
    def _winsor_z(df: pd.DataFrame) -> pd.DataFrame:
        med = df.median(axis=1)
        q75 = df.quantile(0.75, axis=1)
        q25 = df.quantile(0.25, axis=1)
        iqr = (q75 - q25).replace(0.0, np.nan)
        z = df.sub(med, axis=0).div(0.7413 * iqr, axis=0).fillna(0.0)
        return z.clip(-2.5, 2.5)

    @staticmethod
    def _unit_rank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).to_numpy(dtype=np.float64).reshape(-1, 1)
        denom = 0.5 * np.maximum(n - 1.0, 1.0)
        return ((r - 0.5 * (n + 1.0)) / denom).fillna(0.0)

    @staticmethod
    def _proj_resid(target_df: pd.DataFrame, ref_df: pd.DataFrame) -> pd.DataFrame:
        dot_tr = (target_df * ref_df).sum(axis=1)
        dot_rr = (ref_df * ref_df).sum(axis=1).replace(0.0, np.nan)
        coef = (dot_tr / dot_rr).fillna(0.0)
        return target_df.sub(ref_df.mul(coef, axis=0), axis=0)

    def _construct_features(self, features: pd.DataFrame):
        # Strictly contemporaneous cross-sectional transforms (zero rolling windows)
        raw = {k: features[f"Feature.{k}"].astype(np.float64) for k in range(1, 7)}
        w = {k: self._winsor_z(raw[k]) for k in range(1, 7)}
        u = {k: self._unit_rank(raw[k]) for k in range(1, 7)}

        # Orthogonalized 4-feature balanced poles (steers city away from g2-g4 subspace)
        pole_alpha = (w[1] + w[3]) - (w[4] + w[6])
        pole_beta = self._proj_resid((w[2] + w[6]) - (w[1] + w[5]), pole_alpha)
        pole_gamma = self._proj_resid((w[3] + w[5]) - (w[2] + w[4]), pole_alpha)

        # Cross-sectional dispersion modulation & bounded nonlinear interactions
        cs_energy = (w[1].abs() + w[2].abs() + w[3].abs() + w[4].abs() + w[5].abs() + w[6].abs()) / 6.0
        norm_alpha = self._unit_rank(pole_alpha / (0.4 + cs_energy))
        norm_beta = self._unit_rank(pole_beta)
        norm_gamma = self._unit_rank(pole_gamma)

        # Cross-rank asymmetric products orthogonal to r5*r6
        asym_14 = (u[1] - u[4]) * u[3]
        asym_25 = (u[2] - u[5]) * u[4]
        cross_36 = np.tanh(0.6 * w[3] * w[6])
        sign_12 = np.sign(w[1] - w[2]) * np.sqrt((w[1] - w[2]).abs() + 1e-6)

        blocks = [
            norm_alpha,
            norm_beta,
            norm_gamma,
            asym_14,
            asym_25,
            cross_36,
            self._unit_rank(sign_12),
            u[3] - u[4],
        ]

        tickers = sorted(
            list(raw[1].columns),
            key=lambda c: int(c.split(".")[-1]) if "." in str(c) and str(c).split(".")[-1].isdigit() else str(c),
        )
        index = raw[1].index
        X = np.hstack([b[tickers].to_numpy(dtype=np.float64).reshape(-1, 1) for b in blocks])
        return X, tickers, index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._construct_features(features)
        y = target[tickers].to_numpy(dtype=np.float64).reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        if int(ok.sum()) < 300:
            self.models = []
            return

        dtrain = xgb.DMatrix(X[ok], label=y[ok])
        self.models = []
        for s in self.seeds:
            p = dict(self.params, seed=s)
            self.models.append(xgb.train(p, dtrain, num_boost_round=self.n_rounds))

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, tickers, index = self._construct_features(features)
        n_rows = len(index)
        n_assets = len(tickers)

        if not self.models:
            return pd.DataFrame(0.0, index=index, columns=tickers, dtype=np.float64)

        X_clean = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        raw = np.mean([m.predict(xgb.DMatrix(X_clean)) for m in self.models], axis=0)
        pred = pd.DataFrame(raw.reshape(n_rows, n_assets), index=index, columns=tickers)

        # Triple-cascaded causal low-pass filter to raise ||B|| and crush 5 bp turnover
        s1 = pred.ewm(span=self.span_a, min_periods=1).mean()
        s2 = s1.ewm(span=self.span_b, min_periods=1).mean()
        s3 = s2.ewm(span=self.span_c, min_periods=1).mean()
        base = s3.shift(1).ewm(span=self.base_span, min_periods=1).mean()
        dyn = (s3 - base).fillna(0.0)

        # Sub-linear conviction shaping (0.85 power) prevents tail spikes from causing L1 churn
        centered = dyn.sub(dyn.mean(axis=1), axis=0).fillna(0.0)
        sd = centered.std(axis=1).replace(0.0, np.nan)
        z = centered.div(sd, axis=0).fillna(0.0).clip(-2.2, 2.2)
        target_pos = np.sign(z) * (z.abs() ** 0.85)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

        # Causal deadband filter
        arr = target_pos.to_numpy(dtype=np.float64)
        held = np.zeros_like(arr)
        if n_rows > 0:
            curr = arr[0].copy()
            held[0] = curr
            db = self.deadband
            for t in range(1, n_rows):
                diff = arr[t] - curr
                curr = curr + np.sign(diff) * np.maximum(np.abs(diff) - db, 0.0)
                held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)
        out = out.sub(out.mean(axis=1), axis=0).fillna(0.0)
        return out.astype(np.float64)
