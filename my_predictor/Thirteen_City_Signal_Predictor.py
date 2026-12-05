# /// script
# dependencies = [
#   "numpy",
#   "pandas",
# ]
# ///

import warnings
import numpy as np
import pandas as pd
from predictor import Predictor

warnings.filterwarnings("ignore")


class ThirteenCitySignalPredictor(Predictor):
    """13-signal contemporaneous cross-sectional predictor aligned with contest rules."""

    N_SIGNALS = 13

    def __init__(self):
        self.weights = None
        self.ridge_alpha = 7500.0
        self.smooth_span = 48
        self.clip_val = 2.5

    @staticmethod
    def _demean_rows(df: pd.DataFrame) -> pd.DataFrame:
        cleaned = df.replace([np.inf, -np.inf], np.nan)
        centered = cleaned.sub(cleaned.mean(axis=1), axis=0)
        return centered.fillna(0.0)

    @classmethod
    def _csrank(cls, df: pd.DataFrame) -> pd.DataFrame:
        cleaned = df.replace([np.inf, -np.inf], np.nan)
        ranks = cleaned.rank(axis=1, method="average")
        counts = cleaned.notna().sum(axis=1).to_numpy(dtype=np.float64).reshape(-1, 1)
        denom = np.maximum(counts - 1.0, 1.0)
        scaled = (ranks.to_numpy(dtype=np.float64) - 0.5 * (counts + 1.0)) / (0.5 * denom)
        out = pd.DataFrame(scaled, index=df.index, columns=df.columns, dtype=np.float64)
        return cls._demean_rows(out)

    @classmethod
    def _cs_unit_norm(cls, df: pd.DataFrame) -> pd.DataFrame:
        centered = cls._demean_rows(df)
        norms = np.sqrt((centered.to_numpy(dtype=np.float64) ** 2).sum(axis=1, keepdims=True))
        safe_norms = np.where(norms > 1e-12, norms, 1.0)
        scaled = np.where(norms > 1e-12, centered.to_numpy(dtype=np.float64) / safe_norms, 0.0)
        out = pd.DataFrame(scaled, index=df.index, columns=df.columns, dtype=np.float64)
        return cls._demean_rows(out)

    @classmethod
    def _orthogonalize_cross_section(
        cls, candidate: pd.DataFrame, prior_list: list[pd.DataFrame]
    ) -> pd.DataFrame:
        """Project each timestamp cross-section orthogonal to prior signals."""
        residual = cls._cs_unit_norm(candidate)
        for prior in prior_list:
            basis = cls._cs_unit_norm(prior)
            proj_coeff = (residual.to_numpy(dtype=np.float64) * basis.to_numpy(dtype=np.float64)).sum(
                axis=1, keepdims=True
            )
            residual = cls._cs_unit_norm(
                residual.to_numpy(dtype=np.float64) - proj_coeff * basis.to_numpy(dtype=np.float64)
            )
            residual = pd.DataFrame(
                residual, index=candidate.index, columns=candidate.columns, dtype=np.float64
            )
        return residual

    def _build_13_signals(self, features: pd.DataFrame) -> tuple[list[pd.DataFrame], list[str], pd.Index]:
        feats = {i: features[f"Feature.{i}"].astype(np.float64) for i in range(1, 7)}
        ranks = {i: self._csrank(feats[i]) for i in range(1, 7)}
        tickers = list(ranks[1].columns)
        index = ranks[1].index

        # 13 distinct contemporaneous cross-sectional signal candidates across levels,
        # spreads, dispersion, and multi-feature interactions.
        raw_candidates = [
            ranks[1],
            ranks[2],
            ranks[3],
            ranks[4],
            ranks[5],
            ranks[6],
            self._csrank(feats[1] - feats[2]),
            self._csrank(feats[3] - feats[4]),
            self._csrank(feats[5] - feats[6]),
            self._csrank(ranks[1] - ranks[3]),
            self._csrank(ranks[2] - ranks[4]),
            self._csrank((ranks[1] - ranks[2]) * ranks[5]),
            self._csrank((ranks[3] - ranks[4]) * ranks[6]),
        ]

        signals: list[pd.DataFrame] = []
        for cand in raw_candidates[: self.N_SIGNALS]:
            orth_sig = self._orthogonalize_cross_section(cand, signals)
            signals.append(orth_sig)

        return signals, tickers, index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        signals, tickers, _ = self._build_13_signals(features)
        y_df = self._demean_rows(target[tickers].astype(np.float64))

        X = np.hstack([sig[tickers].to_numpy(dtype=np.float64).reshape(-1, 1) for sig in signals])
        y = y_df.to_numpy(dtype=np.float64).reshape(-1)

        valid = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X_ok = X[valid]
        y_ok = y[valid]

        n_samples, n_feat = X_ok.shape
        if n_samples < max(n_feat * 4, 20):
            self.weights = np.zeros(n_feat, dtype=np.float64)
            return

        penalty = max(float(self.ridge_alpha), 0.05 * float(n_samples))
        xtx = X_ok.T @ X_ok + penalty * np.eye(n_feat, dtype=np.float64)
        xty = X_ok.T @ y_ok
        self.weights = np.linalg.solve(xtx, xty)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        signals, tickers, index = self._build_13_signals(features)
        X = np.hstack([sig[tickers].to_numpy(dtype=np.float64).reshape(-1, 1) for sig in signals])
        X_clean = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        if self.weights is None or self.weights.shape[0] != X_clean.shape[1]:
            raw_pred = np.zeros(X_clean.shape[0], dtype=np.float64)
        else:
            raw_pred = X_clean @ self.weights

        pred = pd.DataFrame(
            raw_pred.reshape(-1, len(tickers)),
            index=index,
            columns=tickers,
            dtype=np.float64,
        )
        pred = self._demean_rows(pred)

        # Causal EWM smoothing to reduce 5 bp turnover drag, plus causal removal of
        # expanding historical tilt (matching demo_engineered.py's anti-overfit pattern).
        smoothed = pred.ewm(span=self.smooth_span, min_periods=1).mean()
        expanding_tilt = smoothed.shift(1).expanding(min_periods=1).mean().fillna(0.0)
        net_pred = self._demean_rows(smoothed - expanding_tilt)

        # Normalize cross-sectional scale per row and clip extremes without row-index schedules.
        row_std = net_pred.std(axis=1, ddof=0)
        valid_std = row_std > 1e-12
        safe_std = row_std.where(valid_std, 1.0)
        scaled = net_pred.div(safe_std, axis=0).where(valid_std, 0.0).clip(-self.clip_val, self.clip_val)
        return self._demean_rows(scaled).astype(np.float64)
