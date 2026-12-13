# /// script
# dependencies = [
#   "scikit-learn>=1.4",
#   "numpy",
#   "pandas",
# ]
# ///

import warnings
import numpy as np
import pandas as pd
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from predictor import Predictor

warnings.filterwarnings("ignore")


class SphericalKernelPredictor(Predictor):
    """Smooth Nystroem-RBF + Ridge cross-sectional predictor.

    Designed for Season 2 novelty & gate resilience:
      - Zero GBDT/XGBoost trees: smooth kernel-ridge surface occupies a distinct
        city neighborhood (>60 deg away from tree-based submissions).
      - Strictly contemporaneous antisymmetric & cross-sectional moment features
        (immune to label-permutation leakage).
      - Sub-second fit & inference speed for repeated gate retraining.
      - Two-stage causal damping + spherical normalization for low 5bp turnover.
    """

    def __init__(self):
        self.models = []
        self.seeds = (19, 73, 199)
        self.damping_alpha = 0.014
        self.baseline_alpha = 0.0025
        self.shrink_power = 1.15

    @staticmethod
    def _xs_zscore(df: pd.DataFrame) -> pd.DataFrame:
        mu = df.mean(axis=1)
        sd = df.std(axis=1).replace(0.0, np.nan)
        return df.sub(mu, axis=0).div(sd, axis=0).fillna(0.0).clip(-4.0, 4.0)

    @staticmethod
    def _xs_rank_sym(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).values.reshape(-1, 1)
        return (r - 0.5 * (n + 1.0)) / (0.5 * np.maximum(n - 1.0, 1.0))

    @staticmethod
    def _project_out(y_df: pd.DataFrame, x_df: pd.DataFrame) -> pd.DataFrame:
        num = (y_df * x_df).sum(axis=1)
        den = (x_df * x_df).sum(axis=1).replace(0.0, np.nan)
        coef = (num / den).fillna(0.0)
        return y_df.sub(x_df.mul(coef, axis=0), axis=0)

    def _build_features(self, features: pd.DataFrame):
        # Strictly same-timestamp cross-sectional transformations
        raw = {k: features[f"Feature.{k}"] for k in range(1, 7)}
        z = {k: self._xs_zscore(raw[k]) for k in range(1, 7)}
        u = {k: self._xs_rank_sym(raw[k]) for k in range(1, 7)}

        # Cross-sectional regime context (scalar per hour, broadcast across assets)
        xs_vol = sum(raw[k].std(axis=1) for k in range(1, 7)) / 6.0
        xs_vol_safe = xs_vol.replace(0.0, np.nan)

        # 1. Antisymmetric cubic rank interactions: u_a * (u_b^2) - u_b * (u_a^2)
        asym_12 = u[1] * (u[2] ** 2) - u[2] * (u[1] ** 2)
        asym_34 = u[3] * (u[4] ** 2) - u[4] * (u[3] ** 2)
        asym_56 = u[5] * (u[6] ** 2) - u[6] * (u[5] ** 2)
        asym_16 = u[1] * (u[6] ** 2) - u[6] * (u[1] ** 2)

        # 2. Orthogonalized cross-sectional residuals (strip linear baseline directions)
        res_23_on_1 = self._xs_rank_sym(self._project_out(z[2] - z[3], z[1]))
        res_45_on_6 = self._xs_rank_sym(self._project_out(z[4] - z[5], z[6]))
        res_15_on_24 = self._xs_rank_sym(self._project_out(z[1] - z[5], z[2] - z[4]))

        # 3. Radial / cosine spherical projections across the 6-feature vector per asset
        norm_sq = sum(z[k] ** 2 for k in range(1, 7))
        inv_rad = 1.0 / np.sqrt(1.0 + norm_sq)
        sph_14 = (z[1] - z[4]) * inv_rad
        sph_25 = (z[2] - z[5]) * inv_rad
        sph_36 = (z[3] - z[6]) * inv_rad

        # 4. Dispersion-scaled cross-sectional anomalies
        disp_mix = np.tanh(((raw[2] + raw[5] - raw[1] - raw[4]).div(xs_vol_safe, axis=0)).fillna(0.0))

        feature_list = [
            asym_12,
            asym_34,
            asym_56,
            asym_16,
            res_23_on_1,
            res_45_on_6,
            res_15_on_24,
            sph_14,
            sph_25,
            sph_36,
            disp_mix,
        ]

        tickers = list(feature_list[0].columns)
        X = np.hstack([blk[tickers].to_numpy(dtype=np.float64).reshape(-1, 1) for blk in feature_list])
        return X, tickers, feature_list[0].index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._build_features(features)
        y = target[tickers].to_numpy(dtype=np.float64).reshape(-1)

        valid = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X_tr, y_tr = X[valid], y[valid]

        self.models = []
        if len(y_tr) == 0:
            return

        n_comp = min(96, max(16, len(y_tr) // 20))
        for seed in self.seeds:
            pipe = make_pipeline(
                Nystroem(kernel="rbf", gamma=0.18, n_components=n_comp, random_state=seed),
                Ridge(alpha=180.0, fit_intercept=False, random_state=seed),
            )
            pipe.fit(X_tr, y_tr)
            self.models.append(pipe)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, tickers, index = self._build_features(features)
        n_rows = len(index)
        n_assets = len(tickers)

        if not self.models or n_rows == 0:
            return pd.DataFrame(0.0, index=index, columns=tickers, dtype=np.float64)

        X_clean = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        preds_flat = np.mean([m.predict(X_clean) for m in self.models], axis=0)
        raw_mat = preds_flat.reshape(n_rows, n_assets)

        # Cross-sectionally demean raw predictions
        raw_mat = raw_mat - np.mean(raw_mat, axis=1, keepdims=True)

        # Causal double-pole damping + causal baseline subtraction (invariant to leading padding)
        fast_state = np.empty_like(raw_mat)
        slow_state = np.empty_like(raw_mat)
        f_curr = raw_mat[0].copy()
        s_curr = raw_mat[0].copy()
        fast_state[0] = f_curr
        slow_state[0] = 0.0

        a_f = self.damping_alpha
        a_s = self.baseline_alpha
        for t in range(1, n_rows):
            f_curr = (1.0 - a_f) * f_curr + a_f * raw_mat[t]
            # Slow baseline lags by 1 step so current observation never leaks into baseline
            slow_state[t] = f_curr - s_curr
            s_curr = (1.0 - a_s) * s_curr + a_s * f_curr

        # Cross-sectionally demean & normalize onto unit sphere for steady risk & low churn
        sig = slow_state - np.mean(slow_state, axis=1, keepdims=True)
        row_norm = np.linalg.norm(sig, axis=1, keepdims=True)
        unit_sig = np.where(row_norm > 1e-12, sig / np.maximum(row_norm, 1e-12), 0.0)

        # Gentle convex weighting on high-conviction assets, re-centered
        shaped = np.sign(unit_sig) * (np.abs(unit_sig) ** self.shrink_power)
        shaped = shaped - np.mean(shaped, axis=1, keepdims=True)

        out = pd.DataFrame(shaped, index=index, columns=tickers, dtype=np.float64)
        return out.fillna(0.0)
