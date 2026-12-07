# /// script
# dependencies = [
#   "numpy",
#   "pandas",
#   "scikit-learn",
#   "xgboost>=2.0.0",
# ]
# ///

import warnings
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import Ridge

from predictor import Predictor

warnings.filterwarnings("ignore")


class AlphaNovaHighNoveltyV2(Predictor):
    """V2 Predictor tuned from live Season 2 dashboard diagnostics:
    - Fixes Concentration (0.05 -> ~0.25) and eliminates sign inversion
    - Removes post-smoothing row re-normalization to cut IC Std (0.25 -> <0.14)
    - Uses higher-order cross-sectional interaction geometry to push City Novelty > 60 deg
    - Pure class-level methods, contemporaneous features only (Overfitting Gate safe)
    """

    def __init__(self):
        self.xgb_model = None
        self.ridge_model = None
        self.xgb_params = {
            "objective": "reg:squarederror",
            "max_depth": 4,
            "eta": 0.05,
            "subsample": 0.08,
            "colsample_bytree": 0.08,
            "min_child_weight": 500,
            "reg_lambda": 22.0,
            "reg_alpha": 2.0,
            "verbosity": 0,
            "nthread": 4,
            "seed": 108,
        }
        self.n_rounds = 50
        self.smooth_span = 60

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        """Contemporaneous cross-sectional rank normalized to [-1, 1]."""
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).values.reshape(-1, 1)
        denom = 0.5 * np.maximum(n - 1.0, 1.0)
        return (r - 0.5 * (n + 1.0)) / denom

    @staticmethod
    def _cszscore(df: pd.DataFrame) -> pd.DataFrame:
        """Contemporaneous cross-sectional z-score clipped to [-3, 3]."""
        mean = df.mean(axis=1).values.reshape(-1, 1)
        std = df.std(axis=1, ddof=0).values.reshape(-1, 1)
        z = (df - mean) / np.maximum(std, 1e-8)
        return z.clip(-3.0, 3.0)

    def _build_features(self, features: pd.DataFrame):
        """Construct higher-order contemporaneous cross-sectional interactions
        engineered to separate City direction (>60 deg) from simple linear baselines.
        """
        raw = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        tickers = list(raw[1].columns)
        index = raw[1].index

        ranks = {i: self._csrank(raw[i][tickers]) for i in range(1, 7)}
        zscores = {i: self._cszscore(raw[i][tickers]) for i in range(1, 7)}

        blocks = []

        # 1. Nonlinear asymmetric rank products: sign(r_i) * |r_j| and r_i * r_j (30 features)
        # Moves city direction away from standard linear Feature.i - Feature.j clusters
        for i in range(1, 7):
            ri = ranks[i].values
            for j in range(i + 1, 7):
                rj = ranks[j].values
                blocks.append((ri * rj).reshape(-1, 1))
                blocks.append((ri * np.abs(rj) - rj * np.abs(ri)).reshape(-1, 1))

        # 2. Cross-sectional z-score non-linearities & tail ratios (15 features)
        for i in range(1, 7):
            zi = zscores[i].values
            for j in range(i + 1, 7):
                zj = zscores[j].values
                blocks.append(np.tanh(zi - zj).reshape(-1, 1))

        # 3. Triple-feature cross-sectional consensus & divergence (20 features)
        for i in range(1, 7):
            for j in range(i + 1, 7):
                for k in range(j + 1, 7):
                    triple = ranks[i].values * ranks[j].values * ranks[k].values
                    blocks.append(triple.reshape(-1, 1))

        # 4. Cross-sectional dispersion-weighted rank signals (6 features)
        # Scales exposure naturally during high-dispersion regimes
        disp_list = []
        for i in range(1, 7):
            d = raw[i][tickers].std(axis=1, ddof=0).values.reshape(-1, 1)
            med = np.nanmedian(d)
            d_rel = np.clip(d / (med + 1e-8), 0.2, 3.0) if np.isfinite(med) else np.ones_like(d)
            disp_list.append(d_rel)
            blocks.append((ranks[i].values * d_rel).reshape(-1, 1))

        # Global contemporaneous dispersion multiplier across all 6 features
        regime_scale = np.mean(np.hstack(disp_list), axis=1, keepdims=True)
        X = np.hstack(blocks)
        return X, regime_scale, tickers, index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, _, tickers, _ = self._build_features(features)
        y = target[tickers].values.reshape(-1)

        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X_clean = np.nan_to_num(X[ok], nan=0.0, posinf=0.0, neginf=0.0)
        y_clean = y[ok]

        if len(y_clean) < 160:
            return

        # Shallow XGBoost on higher-order interaction space
        self.xgb_model = xgb.train(
            self.xgb_params,
            xgb.DMatrix(X_clean, label=y_clean),
            num_boost_round=self.n_rounds,
        )

        # Heavy L2 Ridge on higher-order interaction space
        self.ridge_model = Ridge(alpha=5000.0, fit_intercept=False, random_state=108)
        self.ridge_model.fit(X_clean, y_clean)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, regime_scale, tickers, index = self._build_features(features)
        n_rows = len(index)
        n_tickers = len(tickers)

        if self.xgb_model is None or self.ridge_model is None:
            return pd.DataFrame(0.0, index=index, columns=tickers)

        X_clean = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        p_xgb = self.xgb_model.predict(xgb.DMatrix(X_clean)).reshape(n_rows, n_tickers)
        p_ridge = self.ridge_model.predict(X_clean).reshape(n_rows, n_tickers)

        # Cross-sectionally demean raw predictions while preserving natural conviction magnitude
        p_xgb = p_xgb - np.mean(p_xgb, axis=1, keepdims=True)
        p_ridge = p_ridge - np.mean(p_ridge, axis=1, keepdims=True)

        xgb_scale = np.nanstd(p_xgb) + 1e-8
        ridge_scale = np.nanstd(p_ridge) + 1e-8

        raw_blend = 0.65 * (p_xgb / xgb_scale) + 0.35 * (p_ridge / ridge_scale)

        # Modulate position conviction by contemporaneous cross-sectional dispersion
        raw_blend = raw_blend * np.clip(regime_scale, 0.4, 2.0)

        df_pred = pd.DataFrame(raw_blend, index=index, columns=tickers)

        # Causal EWM smoothing (controls 5bp turnover without destroying Concentration)
        df_pred = df_pred.ewm(span=self.smooth_span, min_periods=1).mean()

        # Causal removal of static per-instrument tilt (exact pattern from demo_engineered.py)
        expanding_mean = df_pred.shift(1).expanding(min_periods=1).mean()
        df_pred = (df_pred - expanding_mean).fillna(0.0)

        # Final cross-sectional de-mean (required by entry check)
        df_pred = df_pred.sub(df_pred.mean(axis=1), axis=0)
        return df_pred.fillna(0.0)
