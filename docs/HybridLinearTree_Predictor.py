# /// script
# dependencies = [
#   "numpy",
#   "pandas",
#   "scikit-learn",
#   "xgboost>=3.2.0",
# ]
# ///

import warnings

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import Ridge

from predictor import Predictor

warnings.filterwarnings("ignore")


class HybridLinearTreePredictor(Predictor):
    """Contemporaneous cross-sectional Ridge + shallow XGBoost ensemble.

    Designed for Season 2:
    - 100% same-hour cross-sectional features (no rolling windows) to clear the
      permuted-label overfitting gate.
    - Pairwise rank products & dispersion interactions give the Ridge core
      nonlinear expressive power with minimal variance.
    - Blended with a heavily constrained depth-2 XGBoost for step interactions.
    - Causal EWM smoothing + expanding-mean tilt removal for 5bp turnover control.
    """

    def __init__(self):
        self.ridge = Ridge(alpha=500.0, fit_intercept=False)
        self.xgb_model = None
        self.xgb_params = {
            "objective": "reg:squarederror",
            "max_depth": 2,
            "eta": 0.04,
            "subsample": 0.75,
            "colsample_bytree": 0.75,
            "min_child_weight": 500,
            "reg_lambda": 10.0,
            "reg_alpha": 2.0,
            "seed": 42,
            "verbosity": 0,
            "nthread": 4,
        }
        self.n_rounds = 25
        self.linear_weight = 0.70
        self.ewm_span = 120

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        """Cross-sectional rank mapped to [-1, 1], NaN-aware per row."""
        r = df.rank(axis=1)
        n = df.notna().sum(axis=1).values.reshape(-1, 1)
        return (r - 0.5 * (n + 1)) / (0.5 * np.maximum(n - 1, 1))

    @staticmethod
    def _cszscore(df: pd.DataFrame) -> pd.DataFrame:
        """Cross-sectional z-score per row, clipped to [-4, 4] for stability."""
        mean = df.mean(axis=1).values.reshape(-1, 1)
        std = df.std(axis=1).values.reshape(-1, 1)
        z = (df - mean) / np.where(std > 1e-8, std, 1.0)
        return z.clip(-4.0, 4.0).fillna(0.0)

    def _build_features(self, features: pd.DataFrame):
        """Construct purely contemporaneous cross-sectional interaction blocks."""
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        tickers = list(g[1].columns)
        index = g[1].index

        # 1. Base cross-sectional ranks [-1, 1]
        r = {i: self._csrank(g[i][tickers]) for i in range(1, 7)}

        blocks = []
        for i in range(1, 7):
            blocks.append(r[i])

        # 2. Cross-sectional rank differences (relative feature spreads)
        pairs = [(1, 2), (1, 3), (1, 6), (2, 4), (3, 4), (5, 6)]
        for i, j in pairs:
            blocks.append(self._csrank(g[i][tickers] - g[j][tickers]))

        # 3. Pairwise rank products (nonlinear interactions for Ridge)
        for i, j in pairs:
            blocks.append(r[i] * r[j])

        # 4. Cross-sectional dispersion modulation (regime conditioning without lookback)
        # Measures how spread out Feature.1 and Feature.6 are across the 20 assets at hour t
        disp_1 = self._csrank(g[1][tickers].std(axis=1).to_frame()).values
        disp_6 = self._csrank(g[6][tickers].std(axis=1).to_frame()).values
        blocks.append(r[1] * disp_1)
        blocks.append(r[6] * disp_6)

        X = np.hstack([b.values.reshape(-1, 1) for b in blocks])
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        return X, tickers, index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._build_features(features)
        y = target[tickers].values.reshape(-1)

        # Exclude unrealized zero-target warmup rows and NaNs
        valid = np.isfinite(y) & (np.abs(y) > 1e-12)
        if valid.sum() < 100:
            valid = np.isfinite(y)

        X_train = X[valid]
        y_train = y[valid]

        # Fit Ridge linear core
        self.ridge.fit(X_train, y_train)

        # Fit low-capacity XGBoost component
        dtrain = xgb.DMatrix(X_train, label=y_train)
        self.xgb_model = xgb.train(
            self.xgb_params,
            dtrain,
            num_boost_round=self.n_rounds,
        )

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        assert self.xgb_model is not None, "Must call train() before predict()"
        X, tickers, index = self._build_features(features)
        n_tickers = len(tickers)

        # Raw predictions from both components
        pred_lin = self.ridge.predict(X).reshape(-1, n_tickers)
        pred_tree = self.xgb_model.predict(xgb.DMatrix(X)).reshape(-1, n_tickers)

        df_lin = self._cszscore(pd.DataFrame(pred_lin, index=index, columns=tickers))
        df_tree = self._cszscore(pd.DataFrame(pred_tree, index=index, columns=tickers))

        # Blend normalized cross-sectional scores
        blended = (
            self.linear_weight * df_lin
            + (1.0 - self.linear_weight) * df_tree
        )

        # 1. Causal exponential smoothing to control 5bp transaction cost
        smoothed = blended.ewm(span=self.ewm_span, min_periods=1).mean()

        # 2. Causal removal of static per-instrument tilt (hardens against overfitting gate)
        expanding_tilt = smoothed.shift(1).expanding(min_periods=1).mean()
        detilted = (smoothed - expanding_tilt).fillna(0.0)

        # 3. Strict cross-sectional de-meaning (entry check requirement)
        out = detilted.sub(detilted.mean(axis=1), axis=0)
        return out.fillna(0.0)
