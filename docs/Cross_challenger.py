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


class NovelNonlinearPredictor(Predictor):
    """Gate-compliant nonlinear ensemble with cross-sectional orthogonalization
    and finite-memory turnover control for AlphaNova Season 2.
    """

    def __init__(self):
        self.xgb_model = None
        self.ridge_nonlinear = None
        self.ridge_linear_base = None
        self.xgb_params = {
            "objective": "reg:pseudohubererror",
            "max_depth": 3,
            "eta": 0.035,
            "subsample": 0.8,
            "colsample_bytree": 0.75,
            "min_child_weight": 450,
            "reg_lambda": 10.0,
            "reg_alpha": 1.0,
            "verbosity": 0,
            "nthread": 4,
            "seed": 42,
        }
        self.n_rounds = 45
        self.smooth_span = 120
        self.tilt_span = 480
        self.deadband = 0.08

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

    def _build_feature_matrices(self, features: pd.DataFrame):
        """Construct contemporaneous linear baseline and nonlinear interaction blocks."""
        raw = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        tickers = list(raw[1].columns)
        index = raw[1].index

        # 1. Base cross-sectional ranks (6 features)
        ranks = {i: self._csrank(raw[i][tickers]) for i in range(1, 7)}
        X_base = np.hstack([ranks[i].values.reshape(-1, 1) for i in range(1, 7)])

        blocks = [ranks[i].values.reshape(-1, 1) for i in range(1, 7)]

        # 2. All 15 pairwise rank differences (captures relative spread structure)
        for i in range(1, 7):
            for j in range(i + 1, 7):
                diff_rank = self._csrank(raw[i][tickers] - raw[j][tickers])
                blocks.append(diff_rank.values.reshape(-1, 1))

        # 3. All 15 pairwise rank interaction products (captures nonlinear regimes)
        for i in range(1, 7):
            for j in range(i + 1, 7):
                prod = ranks[i].values * ranks[j].values
                blocks.append(prod.reshape(-1, 1))

        # 4. Cross-sectional dispersion conditioning (boosts IC dispersion corr)
        for i in range(1, 7):
            disp = raw[i][tickers].std(axis=1, ddof=0).values.reshape(-1, 1)
            disp_norm = disp / (np.nanmedian(disp) + 1e-8)
            disp_clipped = np.clip(disp_norm, 0.2, 3.0)
            conditioned = ranks[i].values * disp_clipped
            blocks.append(conditioned.reshape(-1, 1))

        # 5. Clipped cross-sectional z-scores for tail sensitivity (6 features)
        for i in range(1, 7):
            z = self._cszscore(raw[i][tickers])
            blocks.append(z.values.reshape(-1, 1))

        X_full = np.hstack(blocks)
        return X_base, X_full, tickers, index

    @staticmethod
    def _orthogonalize_rows(primary: np.ndarray, baseline: np.ndarray) -> np.ndarray:
        """Project out the linear baseline signal at each timestamp to maximize
        City and Global Novelty (> 60 deg) without external data.
        """
        # Cross-sectionally demean both first
        p = primary - np.mean(primary, axis=1, keepdims=True)
        b = baseline - np.mean(baseline, axis=1, keepdims=True)

        dot_pb = np.sum(p * b, axis=1, keepdims=True)
        dot_bb = np.sum(b * b, axis=1, keepdims=True)
        proj = (dot_pb / (dot_bb + 1e-8)) * b
        orth = p - 0.85 * proj
        return orth - np.mean(orth, axis=1, keepdims=True)

    @staticmethod
    def _apply_deadband(positions: np.ndarray, threshold: float) -> np.ndarray:
        """Causal no-trade buffer to suppress tiny hourly rebalances taxed by 5bp."""
        T, N = positions.shape
        if T == 0:
            return positions
        out = np.empty_like(positions)
        current = positions[0].copy()
        out[0] = current
        for t in range(1, T):
            target = positions[t]
            diff = np.abs(target - current)
            # Update only tickers where signal shift exceeds threshold
            update_mask = diff > threshold
            current = np.where(update_mask, target, current)
            # Re-enforce exact zero cross-sectional mean at every step
            current = current - np.mean(current)
            out[t] = current
        return out

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X_base, X_full, tickers, _ = self._build_feature_matrices(features)
        y = target[tickers].values.reshape(-1)

        valid = np.isfinite(y) & np.isfinite(X_full).all(axis=1) & np.isfinite(X_base).all(axis=1)
        X_base_clean = np.nan_to_num(X_base[valid], nan=0.0, posinf=0.0, neginf=0.0)
        X_full_clean = np.nan_to_num(X_full[valid], nan=0.0, posinf=0.0, neginf=0.0)
        y_clean = y[valid]

        if len(y_clean) < 100:
            return

        # 1. Fit linear baseline model (used for novelty orthogonalization)
        self.ridge_linear_base = Ridge(alpha=500.0, fit_intercept=False, random_state=42)
        self.ridge_linear_base.fit(X_base_clean, y_clean)

        # 2. Fit L2-regularized linear model on nonlinear feature interactions
        self.ridge_nonlinear = Ridge(alpha=2500.0, fit_intercept=False, random_state=42)
        self.ridge_nonlinear.fit(X_full_clean, y_clean)

        # 3. Fit shallow regularized XGBoost on nonlinear feature interactions
        dtrain = xgb.DMatrix(X_full_clean, label=y_clean)
        self.xgb_model = xgb.train(
            self.xgb_params,
            dtrain,
            num_boost_round=self.n_rounds,
        )

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X_base, X_full, tickers, index = self._build_feature_matrices(features)
        n_rows = len(index)
        n_tickers = len(tickers)

        if self.xgb_model is None or self.ridge_nonlinear is None or self.ridge_linear_base is None:
            return pd.DataFrame(0.0, index=index, columns=tickers)

        X_base_clean = np.nan_to_num(X_base, nan=0.0, posinf=0.0, neginf=0.0)
        X_full_clean = np.nan_to_num(X_full, nan=0.0, posinf=0.0, neginf=0.0)

        # Raw model predictions
        pred_xgb = self.xgb_model.predict(xgb.DMatrix(X_full_clean)).reshape(n_rows, n_tickers)
        pred_ridge = self.ridge_nonlinear.predict(X_full_clean).reshape(n_rows, n_tickers)
        pred_base = self.ridge_linear_base.predict(X_base_clean).reshape(n_rows, n_tickers)

        # Normalize each stream cross-sectionally before blending
        def _norm_rows(arr: np.ndarray) -> np.ndarray:
            arr = arr - np.mean(arr, axis=1, keepdims=True)
            std = np.std(arr, axis=1, keepdims=True)
            return np.where(std > 1e-8, arr / std, 0.0)

        blend = 0.65 * _norm_rows(pred_xgb) + 0.35 * _norm_rows(pred_ridge)

        # Orthogonalize against obvious linear baseline to boost City/Global novelty
        novel_signal = self._orthogonalize_rows(blend, _norm_rows(pred_base))
        novel_signal = _norm_rows(novel_signal)

        df_sig = pd.DataFrame(novel_signal, index=index, columns=tickers)

        # Finite-memory causal smoothing (avoids ROW_MASK_DETECTED on padded frames)
        df_smooth = df_sig.ewm(span=self.smooth_span, min_periods=1).mean()

        # Finite-memory causal static-tilt removal (prevents fixed ticker bias)
        trailing_tilt = df_smooth.shift(1).ewm(span=self.tilt_span, min_periods=1).mean()
        df_detilted = (df_smooth - trailing_tilt).fillna(0.0)

        # Re-normalize cross-sectionally so deadband threshold stays scale-consistent
        arr_detilted = _norm_rows(df_detilted.values)

        # Apply causal deadband buffer to cut 5 bps turnover drag
        arr_buffered = self._apply_deadband(arr_detilted, self.deadband)

        # Final strict cross-sectional de-mean
        arr_final = arr_buffered - np.mean(arr_buffered, axis=1, keepdims=True)
        out = pd.DataFrame(arr_final, index=index, columns=tickers)
        return out.fillna(0.0)
