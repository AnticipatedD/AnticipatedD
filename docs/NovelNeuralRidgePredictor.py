import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor

from predictor import Predictor

warnings.filterwarnings("ignore")


class NovelNeuralRidgePredictor(Predictor):
    """Portal-ready Regularized Neural Network + Ridge ensemble for Season 2."""

    def __init__(self):
        self.ridge = Ridge(alpha=1000.0, fit_intercept=False)
        self.mlp = MLPRegressor(
            hidden_layer_sizes=(24, 12),
            activation="tanh",
            solver="adam",
            alpha=3.0,
            batch_size=512,
            learning_rate_init=0.020,
            max_iter=35,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=5,
            random_state=42,
        )
        self.mlp_ready = False
        self.mlp_weight = 0.55
        self.fast_span = 115
        self.slow_span = 185

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        """Cross-sectional rank mapped to [-1, 1], NaN-aware per row."""
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).values.reshape(-1, 1)
        return (r - 0.5 * (n + 1)) / (0.5 * np.maximum(n - 1, 1))

    @staticmethod
    def _cszscore(df: pd.DataFrame) -> pd.DataFrame:
        """Cross-sectional z-score per row, clipped to [-4, 4]."""
        mean = df.mean(axis=1).values.reshape(-1, 1)
        std = df.std(axis=1).values.reshape(-1, 1)
        z = (df - mean) / np.where(std > 1e-8, std, 1.0)
        return z.clip(-4.0, 4.0).fillna(0.0)

    def _build_features(self, features: pd.DataFrame):
        """Purely contemporaneous higher-order cross-sectional interactions."""
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        tickers = sorted(list(g[1].columns))
        index = g[1].index

        # 1. Base cross-sectional ranks in [-1, 1]
        r = {i: self._csrank(g[i][tickers]) for i in range(1, 7)}
        blocks = [r[i] for i in range(1, 7)]

        # 2. Cubic tail emphasis (isolates extreme cross-sectional outliers)
        for i in (1, 2, 5, 6):
            blocks.append(r[i] ** 3)

        # 3. Signed rank-difference spreads across key feature pairs
        diff_pairs = [(1, 2), (1, 6), (2, 3), (3, 4), (4, 5), (5, 6)]
        for i, j in diff_pairs:
            blocks.append(self._csrank(g[i][tickers] - g[j][tickers]))

        # 4. Multiplicative rank interactions (quadratic cross-terms)
        prod_pairs = [(1, 6), (2, 5), (3, 6), (1, 4), (2, 6)]
        for i, j in prod_pairs:
            blocks.append(r[i] * r[j])

        # 5. Cross-sectional dispersion regime modulation (same-hour std rank)
        disp_1 = self._csrank(g[1][tickers].std(axis=1).to_frame()).values
        disp_5 = self._csrank(g[5][tickers].std(axis=1).to_frame()).values
        blocks.append(r[1] * disp_1)
        blocks.append(r[5] * disp_5)

        X = np.hstack([b.values.reshape(-1, 1) for b in blocks])
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        return X, tickers, index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._build_features(features)
        y = target[tickers].values.reshape(-1)

        # Filter out unrealized zero-target warmup stretches and NaNs
        valid = np.isfinite(y) & (np.abs(y) > 1e-12)
        if valid.sum() < 500:
            valid = np.isfinite(y)

        X_train = X[valid]
        y_train = y[valid]

        if len(y_train) == 0:
            return

        self.ridge.fit(X_train, y_train)

        try:
            if len(y_train) >= 200 and np.std(y_train) > 1e-8:
                self.mlp.fit(X_train, y_train)
                self.mlp_ready = True
            else:
                self.mlp_ready = False
        except Exception:
            self.mlp_ready = False

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, tickers, index = self._build_features(features)
        orig_cols = list(features["Feature.1"].columns)
        n_tickers = len(tickers)

        if len(index) == 0:
            return pd.DataFrame(0.0, index=index, columns=orig_cols)

        pred_lin = self.ridge.predict(X).reshape(-1, n_tickers)
        df_lin = self._cszscore(pd.DataFrame(pred_lin, index=index, columns=tickers))

        if self.mlp_ready:
            pred_nn = self.mlp.predict(X).reshape(-1, n_tickers)
            df_nn = self._cszscore(pd.DataFrame(pred_nn, index=index, columns=tickers))
            blended = self.mlp_weight * df_nn + (1.0 - self.mlp_weight) * df_lin
        else:
            blended = df_lin

        # 1. Dual-horizon causal EWM smoothing (controls 5bp L1 turnover cost)
        fast_ewm = blended.ewm(span=self.fast_span, min_periods=1).mean()
        slow_ewm = blended.ewm(span=self.slow_span, min_periods=1).mean()
        smoothed = 0.5 * fast_ewm + 0.5 * slow_ewm

        # 2. Causal removal of static per-instrument tilt (hardens against gate)
        expanding_tilt = smoothed.shift(1).expanding(min_periods=1).mean()
        detilted = (smoothed - expanding_tilt).fillna(0.0)

        # 3. Cross-sectional de-meaning & unit L2 scaling
        centered = detilted.sub(detilted.mean(axis=1), axis=0)
        norms = np.linalg.norm(centered.values, axis=1, keepdims=True)
        scaled = np.where(norms > 1e-8, centered.values / norms, 0.0)

        out = pd.DataFrame(scaled, index=index, columns=tickers)[orig_cols]
        out = out.sub(out.mean(axis=1), axis=0)
        return out.fillna(0.0)
