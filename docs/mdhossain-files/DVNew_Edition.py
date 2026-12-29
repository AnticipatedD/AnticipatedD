import warnings
import numpy as np
import pandas as pd
from predictor import Predictor

warnings.filterwarnings("ignore")


class MyPredictor(Predictor):
    """Multi-horizon cross-sectional rank Ridge predictor with causal detilting
    and L1 soft-threshold position tracking to suppress turnover drag.
    """

    def __init__(self):
        self.weights = None
        self.feat_cols = []
        self.ridge_alpha = 0.05
        self.fast_span = 180
        self.slow_span = 1800
        self.trade_band = 0.04

    @staticmethod
    def _csrank(df: pd.DataFrame) -> np.ndarray:
        """Map each row to cross-sectional uniform ranks in [-1, 1]."""
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).to_numpy(dtype=np.float64).reshape(-1, 1)
        ranked = (r.to_numpy(dtype=np.float64) - 0.5 * (n + 1.0)) / np.maximum(
            0.5 * (n - 1.0), 1.0
        )
        return np.nan_to_num(ranked, nan=0.0, posinf=0.0, neginf=0.0)

    @staticmethod
    def _get_sorted_tickers(cols) -> list:
        def sort_key(c):
            parts = str(c).split(".")
            return (int(parts[-1]), c) if parts[-1].isdigit() else (0, c)

        return sorted(cols, key=sort_key)

    def _design(self, features: pd.DataFrame):
        if not self.feat_cols:
            top_keys = features.columns.get_level_values(0).unique()
            self.feat_cols = sorted(
                [c for c in top_keys if str(c).startswith("Feature.")],
                key=lambda c: int(str(c).split(".")[-1]) if str(c).split(".")[-1].isdigit() else 0,
            )

        base_df = features[self.feat_cols[0]]
        orig_cols = list(base_df.columns)
        tickers = self._get_sorted_tickers(orig_cols)
        index = base_df.index
        T, N = len(index), len(tickers)

        if T == 0 or N == 0:
            return None, tickers, orig_cols, index

        blocks = []
        raw_ranks = {}

        # 1. Contemporaneous & multi-horizon rolling cross-sectional ranks
        for idx, fcol in enumerate(self.feat_cols):
            df = features[fcol][tickers].astype(np.float64)
            r_now = self._csrank(df)
            raw_ranks[idx] = r_now
            blocks.append(r_now)

            for win in (48, 168, 720):
                avg = df.rolling(win, min_periods=1).mean()
                blocks.append(self._csrank(avg))

        # 2. Pairwise cross-feature rank spreads
        n_feats = len(self.feat_cols)
        for i in range(n_feats):
            for j in range(i + 1, n_feats):
                blocks.append(raw_ranks[i] - raw_ranks[j])

        # Shape: (T, N, F)
        X = np.stack(blocks, axis=2)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        return X, tickers, orig_cols, index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _, _ = self._design(features)
        if X is None:
            return

        y = target[tickers].to_numpy(dtype=np.float64)
        valid_rows = np.isfinite(y).all(axis=1) & (np.std(y, axis=1) > 1e-12)
        if valid_rows.sum() < 10:
            return

        # Cross-sectionally rank target per timestamp for outlier-resistant regression
        y_rank = self._csrank(pd.DataFrame(y[valid_rows]))
        A = X[valid_rows].reshape(-1, X.shape[2])
        b = y_rank.reshape(-1)

        n = max(len(b), 1)
        gram = (A.T @ A) / n + self.ridge_alpha * np.eye(A.shape[1], dtype=np.float64)
        self.weights = np.linalg.solve(gram, (A.T @ b) / n)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, tickers, orig_cols, index = self._design(features)
        T, N = len(index), len(tickers)
        if X is None or T == 0 or N == 0 or self.weights is None:
            return pd.DataFrame(0.0, index=index, columns=orig_cols, dtype=np.float64)

        raw_score = X @ self.weights  # (T, N)
        df_score = pd.DataFrame(raw_score, index=index, columns=tickers)

        # Causal EMA smoothing and slow baseline removal
        smooth = df_score.ewm(span=self.fast_span, min_periods=1).mean()
        baseline = smooth.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        signal = (smooth - baseline).fillna(0.0)

        # Cross-sectional z-score and unit-L2 normalization
        mat = signal.to_numpy(dtype=np.float64)
        mat -= np.mean(mat, axis=1, keepdims=True)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        target_pos = np.where(norms > 1e-12, mat / norms, 0.0)

        # L1 soft-threshold deadband to suppress transaction fee drag
        held = np.zeros_like(target_pos)
        curr = target_pos[0].copy()
        held[0] = curr
        band = self.trade_band
        for t in range(1, T):
            diff = target_pos[t] - curr
            move = np.sign(diff) * np.maximum(np.abs(diff) - band, 0.0)
            curr = curr + move
            curr -= np.mean(curr)
            held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)[orig_cols]
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0)
