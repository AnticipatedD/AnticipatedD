# /// script
# dependencies = [
#   "numpy",
#   "pandas",
# ]
# ///

from __future__ import annotations

import logging
import sys
import warnings
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from predictor import Predictor

warnings.filterwarnings("ignore")


def _build_logger() -> logging.Logger:
    logger = logging.getLogger("dispersion_ridge_predictor")
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        )
        logger.addHandler(handler)
        logger.propagate = False
    return logger


logger = _build_logger()


class DispersionKernelRidgePredictor(Predictor):
    """Compact, regularized cross-sectional linear/ridge predictor for signal forecasting."""

    def __init__(self) -> None:
        self.weights: np.ndarray | None = None
        self.ridge_alpha: float = 10000.0
        self.smooth_span: int = 24
        self.slow_span: int = 480
        self.rebalance_alpha: float = 0.18
        self.clip_z: float = 2.5

    @staticmethod
    def _demean_rows(df: pd.DataFrame) -> pd.DataFrame:
        cleaned = df.replace([np.inf, -np.inf], np.nan)
        centered = cleaned.sub(cleaned.mean(axis=1), axis=0)
        return centered.fillna(0.0)

    @staticmethod
    def _csrank_centered(df: pd.DataFrame) -> pd.DataFrame:
        cleaned = df.replace([np.inf, -np.inf], np.nan)
        ranks = cleaned.rank(axis=1, method="average")
        counts = cleaned.notna().sum(axis=1).to_numpy(dtype=np.float64).reshape(-1, 1)
        denom = np.maximum(counts - 1.0, 1.0)
        scaled = (ranks.to_numpy(dtype=np.float64) - 0.5 * (counts + 1.0)) / (0.5 * denom)
        out = pd.DataFrame(scaled, index=df.index, columns=df.columns, dtype=np.float64)
        return out.replace([np.inf, -np.inf], 0.0).fillna(0.0)

    @staticmethod
    def _robust_tanh(df: pd.DataFrame) -> pd.DataFrame:
        cleaned = df.replace([np.inf, -np.inf], np.nan)
        med = cleaned.median(axis=1)
        diff = cleaned.sub(med, axis=0)
        mad = diff.abs().median(axis=1)
        scale = 1.4826 * mad
        valid_scale = scale > 1e-12
        safe_scale = scale.where(valid_scale, 1.0)
        z = diff.div(safe_scale, axis=0).where(valid_scale, 0.0)
        out = pd.DataFrame(
            np.tanh(0.65 * z.to_numpy(dtype=np.float64)),
            index=df.index,
            columns=df.columns,
            dtype=np.float64,
        )
        return out.replace([np.inf, -np.inf], 0.0).fillna(0.0)

    @staticmethod
    def _orthogonalize_against_mean_basis(
        target_df: pd.DataFrame, basis_list: List[pd.DataFrame]
    ) -> pd.DataFrame:
        """Project target cross-sectionally orthogonal to the mean of basis features."""
        res = DispersionKernelRidgePredictor._demean_rows(target_df)
        if not basis_list:
            return res

        basis_mean = DispersionKernelRidgePredictor._demean_rows(
            sum(
                (DispersionKernelRidgePredictor._demean_rows(b) for b in basis_list),
                start=pd.DataFrame(0.0, index=res.index, columns=res.columns),
            )
            / float(len(basis_list))
        )

        num = (res * basis_mean).sum(axis=1)
        den = (basis_mean * basis_mean).sum(axis=1)
        beta = np.where(den > 1e-12, num / np.where(den > 1e-12, den, 1.0), 0.0)
        proj = basis_mean.mul(beta, axis=0)
        return DispersionKernelRidgePredictor._demean_rows(res - proj)

    def _design(self, features: pd.DataFrame) -> Tuple[np.ndarray, List[str], pd.Index]:
        required_cols = [f"Feature.{i}" for i in range(1, 7)]
        missing = [c for c in required_cols if c not in features.columns]
        if missing:
            raise KeyError(f"Missing required feature columns: {missing}")

        tanh_map: Dict[int, pd.DataFrame] = {
            i: self._robust_tanh(features[f"Feature.{i}"]) for i in range(1, 7)
        }
        rank_map: Dict[int, pd.DataFrame] = {
            i: self._csrank_centered(features[f"Feature.{i}"]) for i in range(1, 7)
        }

        basis = [tanh_map[i] for i in range(1, 7)]
        dispersion = (
            sum((tanh_map[i].abs() for i in range(1, 7)), start=pd.DataFrame(0.0, index=tanh_map[1].index, columns=tanh_map[1].columns))
            / 6.0
        )

        # Compact, low-order cross-sectional features to limit degrees of freedom
        raw_blocks: List[pd.DataFrame] = [
            rank_map[2] - rank_map[4],
            rank_map[1] - rank_map[3],
            rank_map[5] - rank_map[6],
            (rank_map[2] - rank_map[3]) * rank_map[6],
            (rank_map[1] - rank_map[4]) * rank_map[5],
            dispersion * (rank_map[5] - rank_map[6]),
        ]

        blocks = [
            self._orthogonalize_against_mean_basis(block, basis) for block in raw_blocks
        ]

        tickers = list(tanh_map[1].columns)
        if not tickers:
            raise ValueError("Feature DataFrame contains no asset columns.")

        X = np.hstack(
            [blk[tickers].to_numpy(dtype=np.float64).reshape(-1, 1) for blk in blocks]
        )
        return X, tickers, tanh_map[1].index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        try:
            X, tickers, _ = self._design(features)
            y_df = self._demean_rows(target[tickers])
            y = y_df.to_numpy(dtype=np.float64).reshape(-1)

            valid_mask = np.isfinite(y) & np.isfinite(X).all(axis=1)
            X_ok = X[valid_mask]
            y_ok = y[valid_mask]

            n_samples, n_feat = X_ok.shape
            if n_samples < max(n_feat * 2, 10):
                logger.warning(
                    "Insufficient valid samples (%d) for %d features; using zero weights.",
                    n_samples,
                    n_feat,
                )
                self.weights = np.zeros(n_feat, dtype=np.float64)
                return

            # Scale ridge penalty smoothly with sample count to prevent noise memorization
            effective_alpha = max(float(self.ridge_alpha), 0.05 * float(n_samples))
            xtx = X_ok.T @ X_ok + effective_alpha * np.eye(n_feat, dtype=np.float64)
            xty = X_ok.T @ y_ok
            self.weights = np.linalg.solve(xtx, xty)
        except Exception as exc:
            logger.error("Error during model training: %s", exc)
            self.weights = None
            raise

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        try:
            X, tickers, index = self._design(features)
            X_clean = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

            if self.weights is None or self.weights.shape[0] != X_clean.shape[1]:
                logger.warning("Model weights uninitialized or mismatched; returning zero signal.")
                raw_pred = np.zeros(X_clean.shape[0], dtype=np.float64)
            else:
                raw_pred = X_clean @ self.weights

            pred_df = pd.DataFrame(
                raw_pred.reshape(-1, len(tickers)),
                index=index,
                columns=tickers,
                dtype=np.float64,
            )
            centered = self._demean_rows(pred_df)

            smoothed = centered.ewm(span=self.smooth_span, min_periods=1).mean()
            slow_drift = (
                smoothed.shift(1)
                .ewm(span=self.slow_span, min_periods=1)
                .mean()
                .fillna(0.0)
            )
            net_signal = self._demean_rows(smoothed - 0.35 * slow_drift)

            row_std = net_signal.std(axis=1)
            valid_std = row_std > 1e-12
            safe_std = row_std.where(valid_std, 1.0)
            z_scores = (
                net_signal.div(safe_std, axis=0)
                .where(valid_std, 0.0)
                .clip(-self.clip_z, self.clip_z)
            )
            z_centered = self._demean_rows(z_scores)

            tracked = z_centered.ewm(alpha=self.rebalance_alpha, adjust=False).mean()
            tracked_centered = self._demean_rows(tracked)

            out_std = tracked_centered.std(axis=1)
            valid_out_std = out_std > 1e-12
            safe_out_std = out_std.where(valid_out_std, 1.0)
            final_pos = (
                tracked_centered.div(safe_out_std, axis=0)
                .where(valid_out_std, 0.0)
                .clip(-self.clip_z, self.clip_z)
            )
            return self._demean_rows(final_pos).astype(np.float64)
        except Exception as exc:
            logger.error("Error during prediction: %s", exc)
            raise
