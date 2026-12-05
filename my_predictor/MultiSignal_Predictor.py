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


def _init_logger() -> logging.Logger:
    logger = logging.getLogger("multi_signal_city_predictor")
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        )
        logger.addHandler(handler)
        logger.propagate = False
    return logger


logger = _init_logger()


class MultiSignalCityPredictor(Predictor):
    """Generates 13 decorrelated cross-sectional signals with ridge scoring and smooth sizing."""

    TARGET_SIGNAL_COUNT: int = 13

    def __init__(self) -> None:
        self.weights: np.ndarray | None = None
        self.ridge_alpha: float = 8000.0
        self.ema_span: int = 20
        self.blend_alpha: float = 0.25
        self.clip_z: float = 2.5

    @staticmethod
    def _demean_rows(df: pd.DataFrame) -> pd.DataFrame:
        cleaned = df.replace([np.inf, -np.inf], np.nan)
        centered = cleaned.sub(cleaned.mean(axis=1), axis=0)
        return centered.fillna(0.0).astype(np.float64)

    @staticmethod
    def _cs_zscore(df: pd.DataFrame) -> pd.DataFrame:
        centered = MultiSignalCityPredictor._demean_rows(df)
        std = centered.std(axis=1, ddof=0)
        valid = std > 1e-12
        safe_std = std.where(valid, 1.0)
        z = centered.div(safe_std, axis=0).where(valid, 0.0)
        return z.replace([np.inf, -np.inf], 0.0).fillna(0.0).astype(np.float64)

    @staticmethod
    def _cs_rank_centered(df: pd.DataFrame) -> pd.DataFrame:
        cleaned = df.replace([np.inf, -np.inf], np.nan)
        ranks = cleaned.rank(axis=1, method="average")
        counts = cleaned.notna().sum(axis=1).to_numpy(dtype=np.float64).reshape(-1, 1)
        denom = np.maximum(counts - 1.0, 1.0)
        scaled = (ranks.to_numpy(dtype=np.float64) - 0.5 * (counts + 1.0)) / (0.5 * denom)
        out = pd.DataFrame(scaled, index=df.index, columns=df.columns, dtype=np.float64)
        return out.replace([np.inf, -np.inf], 0.0).fillna(0.0)

    @staticmethod
    def _orthogonalize_step(
        candidate: pd.DataFrame, prior_signals: List[pd.DataFrame]
    ) -> pd.DataFrame:
        """Remove row-wise linear projection onto each prior cross-sectional signal."""
        residual = MultiSignalCityPredictor._cs_zscore(candidate)
        for prior in prior_signals:
            p_norm = MultiSignalCityPredictor._cs_zscore(prior)
            num = (residual * p_norm).sum(axis=1)
            den = (p_norm * p_norm).sum(axis=1)
            beta = np.where(den > 1e-12, num / np.where(den > 1e-12, den, 1.0), 0.0)
            residual = MultiSignalCityPredictor._cs_zscore(residual - p_norm.mul(beta, axis=0))
        return residual

    def _build_13_signals(self, features: pd.DataFrame) -> Tuple[List[pd.DataFrame], List[str], pd.Index]:
        required = [f"Feature.{i}" for i in range(1, 7)]
        missing = [col for col in required if col not in features.columns]
        if missing:
            raise KeyError(f"Missing required feature columns: {missing}")

        z_feats: Dict[int, pd.DataFrame] = {
            i: self._cs_zscore(features[f"Feature.{i}"]) for i in range(1, 7)
        }
        r_feats: Dict[int, pd.DataFrame] = {
            i: self._cs_rank_centered(features[f"Feature.{i}"]) for i in range(1, 7)
        }

        tickers = list(z_feats[1].columns)
        if not tickers:
            raise ValueError("No asset columns present in features.")
        index = z_feats[1].index

        # Base raw candidates before sequential cross-sectional decorrelation
        candidates: List[pd.DataFrame] = [
            # 1-4: Cross-sectional levels & dispersion
            z_feats[1],
            z_feats[2],
            self._cs_zscore(sum(z_feats[i] for i in range(1, 7)) / 6.0),
            self._cs_zscore(
                np.sqrt(sum(z_feats[i] ** 2 for i in range(1, 7)) / 6.0)
            ),
            # 5-9: Relative cross-sectional spreads & ranks
            self._cs_rank_centered(z_feats[2] - z_feats[4]),
            self._cs_rank_centered(z_feats[1] - z_feats[3]),
            self._cs_rank_centered(z_feats[5] - z_feats[6]),
            self._cs_rank_centered(r_feats[3] - r_feats[5]),
            self._cs_rank_centered(r_feats[4] - r_feats[6]),
            # 10-13: Distinct cross-feature interactions
            self._cs_zscore((r_feats[2] - r_feats[3]) * r_feats[6]),
            self._cs_zscore((r_feats[1] - r_feats[4]) * r_feats[5]),
            self._cs_zscore(z_feats[5] * r_feats[1]),
            self._cs_zscore(z_feats[6] * r_feats[2]),
        ]

        orthogonal_signals: List[pd.DataFrame] = []
        for cand in candidates:
            orth = self._orthogonalize_step(cand, orthogonal_signals)
            orthogonal_signals.append(orth)

        if len(orthogonal_signals) != self.TARGET_SIGNAL_COUNT:
            raise RuntimeError(
                f"Expected {self.TARGET_SIGNAL_COUNT} signals, got {len(orthogonal_signals)}."
            )

        return orthogonal_signals, tickers, index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        try:
            signals, tickers, _ = self._build_13_signals(features)
            y_df = self._demean_rows(target[tickers])

            X = np.hstack(
                [sig[tickers].to_numpy(dtype=np.float64).reshape(-1, 1) for sig in signals]
            )
            y = y_df.to_numpy(dtype=np.float64).reshape(-1)

            valid = np.isfinite(y) & np.isfinite(X).all(axis=1)
            X_ok = X[valid]
            y_ok = y[valid]

            n_samples, n_feat = X_ok.shape
            if n_samples < max(n_feat * 3, 10):
                logger.warning(
                    "Insufficient rows (%d) for %d signals; setting zero weights.",
                    n_samples,
                    n_feat,
                )
                self.weights = np.zeros(n_feat, dtype=np.float64)
                return

            effective_alpha = max(float(self.ridge_alpha), 0.1 * float(n_samples))
            reg_matrix = effective_alpha * np.eye(n_feat, dtype=np.float64)
            self.weights = np.linalg.solve(X_ok.T @ X_ok + reg_matrix, X_ok.T @ y_ok)
        except Exception as exc:
            logger.error("Training failed: %s", exc)
            self.weights = None
            raise

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        try:
            signals, tickers, index = self._build_13_signals(features)
            X = np.hstack(
                [sig[tickers].to_numpy(dtype=np.float64).reshape(-1, 1) for sig in signals]
            )
            X_clean = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

            if self.weights is None or self.weights.shape[0] != X_clean.shape[1]:
                logger.warning("Weights missing or mismatched; returning zero positions.")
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
            smoothed = centered.ewm(span=self.ema_span, min_periods=1).mean()
            z_pos = self._cs_zscore(smoothed).clip(-self.clip_z, self.clip_z)
            z_pos = self._demean_rows(z_pos)

            arr = z_pos.to_numpy(dtype=np.float64)
            out_arr = np.zeros_like(arr, dtype=np.float64)
            if arr.shape[0] > 0:
                out_arr[0] = arr[0]
                alpha = float(np.clip(self.blend_alpha, 0.05, 1.0))
                for t in range(1, arr.shape[0]):
                    out_arr[t] = (1.0 - alpha) * out_arr[t - 1] + alpha * arr[t]

            out_df = pd.DataFrame(out_arr, index=index, columns=tickers, dtype=np.float64)
            return self._demean_rows(out_df)
        except Exception as exc:
            logger.error("Prediction failed: %s", exc)
            raise
