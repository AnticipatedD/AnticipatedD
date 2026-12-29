import warnings
import numpy as np
import pandas as pd
from predictor import Predictor

warnings.filterwarnings("ignore")


class MyPredictor(Predictor):
    """Random Fourier Feature (RBF Kernel) Ridge Regressor with cross-sectional
    spectral residualization and volatility-scaled L1 deadband tracking.
    """

    def __init__(self):
        self.weights = None
        self.rff_W = None
        self.rff_b = None
        self.feat_mean = None
        self.feat_std = None
        self.feat_cols = []

        # Kernel & Ridge hyperparameters
        self.n_rff = 320
        self.gamma = 0.065
        self.ridge_alpha = 25.0
        self.seed = 2026

        # Signal smoothing & execution parameters
        self.fast_span = 160
        self.slow_span = 1850
        self.vol_span = 240
        self.trade_band = 0.055

    @staticmethod
    def _csrank(mat: np.ndarray) -> np.ndarray:
        """Fast vectorized cross-sectional uniform rank in [-1, 1] per row."""
        T, N = mat.shape
        if T == 0 or N == 0:
            return mat
        order = np.argsort(mat, axis=1)
        ranks = np.empty_like(order, dtype=np.float64)
        rows = np.arange(T)[:, None]
        ranks[rows, order] = np.arange(N, dtype=np.float64)
        denom = max(0.5 * (N - 1.0), 1.0)
        return (ranks - 0.5 * (N - 1.0)) / denom

    @staticmethod
    def _ewm_np(mat: np.ndarray, span: int) -> np.ndarray:
        """Fast causal exponential moving average along axis 0."""
        alpha = 2.0 / (span + 1.0)
        out = np.empty_like(mat, dtype=np.float64)
        out[0] = mat[0]
        one_minus = 1.0 - alpha
        for t in range(1, mat.shape[0]):
            out[t] = alpha * mat[t] + one_minus * out[t - 1]
        return out

    @staticmethod
    def _get_sorted_tickers(cols) -> list:
        def sort_key(c):
            parts = str(c).split(".")
            return (int(parts[-1]), c) if parts[-1].isdigit() else (0, c)

        return sorted(cols, key=sort_key)

    def _build_features(self, features: pd.DataFrame):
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

        n_raw = len(self.feat_cols)
        R_now = np.zeros((T, N, n_raw), dtype=np.float64)
        blocks = []

        # 1. Multi-horizon causal EWM ranks & velocity differences
        for k, fcol in enumerate(self.feat_cols):
            raw = features[fcol][tickers].to_numpy(dtype=np.float64)
            raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)

            r0 = self._csrank(raw)
            R_now[:, :, k] = r0
            blocks.append(r0)

            ema_24 = self._csrank(self._ewm_np(raw, 24))
            ema_120 = self._csrank(self._ewm_np(raw, 120))
            ema_480 = self._csrank(self._ewm_np(raw, 480))

            blocks.append(ema_24)
            blocks.append(ema_120)
            blocks.append(ema_480)
            blocks.append(ema_24 - ema_480)  # Medium-to-long trend velocity

        # 2. Cross-sectional spectral residual (remove dominant rank-1 factor per timestamp)
        # Helps isolate idiosyncratic ticker divergence from market-wide shifts
        u, s, vt = np.linalg.svd(R_now, full_matrices=False)
        dominant_mode = (u[:, :, :1] * s[:, None, :1]) @ vt[:, :1, :]
        R_resid = R_now - dominant_mode
        for k in range(n_raw):
            blocks.append(self._csrank(R_resid[:, :, k]))

        # 3. Non-linear cross-feature angular & radial geometry
        radial_energy = np.sqrt(np.mean(R_now ** 2, axis=2))
        blocks.append(self._csrank(radial_energy))

        for i in range(n_raw):
            for j in range(i + 1, n_raw):
                blocks.append(R_now[:, :, i] * R_now[:, :, j])

        X = np.stack(blocks, axis=2)  # (T, N, F)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        return X, tickers, orig_cols, index

    def _rff_transform(self, X_flat: np.ndarray) -> np.ndarray:
        """Project standardized features into Random Fourier Feature space."""
        proj = X_flat @ self.rff_W + self.rff_b
        scale = np.sqrt(2.0 / self.n_rff)
        Z = scale * np.cos(proj)
        # Concatenate linear terms with RBF kernel terms for hybrid capacity
        return np.hstack([X_flat, Z])

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _, index = self._build_features(features)
        if X is None or len(index) < 50:
            return

        Y = target[tickers].to_numpy(dtype=np.float64)
        valid_rows = np.isfinite(Y).all(axis=1) & (np.std(Y, axis=1) > 1e-12)
        if valid_rows.sum() < 20:
            return

        X_v = X[valid_rows]
        Y_v = Y[valid_rows]
        T_v, N, F = X_v.shape

        # Rank-normalize targets cross-sectionally and apply soft winsorization
        Y_rank = self._csrank(Y_v)
        Y_target = np.sign(Y_rank) * (np.abs(Y_rank) ** 1.15)

        X_flat = X_v.reshape(-1, F)
        y_flat = Y_target.reshape(-1)

        self.feat_mean = np.mean(X_flat, axis=0, keepdims=True)
        self.feat_std = np.std(X_flat, axis=0, keepdims=True) + 1e-12
        X_norm = np.clip((X_flat - self.feat_mean) / self.feat_std, -4.0, 4.0)

        # Initialize deterministic Random Fourier Features
        rng = np.random.default_rng(self.seed)
        self.rff_W = rng.normal(0.0, np.sqrt(2.0 * self.gamma), size=(F, self.n_rff))
        self.rff_b = rng.uniform(0.0, 2.0 * np.pi, size=(1, self.n_rff))

        Phi = self._rff_transform(X_norm)
        D = Phi.shape[1]

        # Closed-form Kernel Ridge solution
        n_samples = max(len(y_flat), 1)
        gram = (Phi.T @ Phi) / n_samples + (self.ridge_alpha / n_samples) * np.eye(D)
        rhs = (Phi.T @ y_flat) / n_samples
        self.weights = np.linalg.solve(gram, rhs)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, tickers, orig_cols, index = self._build_features(features)
        T, N = len(index), len(tickers)
        if X is None or T == 0 or N == 0 or self.weights is None:
            return pd.DataFrame(0.0, index=index, columns=orig_cols, dtype=np.float64)

        F = X.shape[2]
        X_flat = X.reshape(-1, F)
        X_norm = np.clip((X_flat - self.feat_mean) / self.feat_std, -4.0, 4.0)
        Phi = self._rff_transform(X_norm)

        raw_pred = (Phi @ self.weights).reshape(T, N)

        # Cross-sectional centering & dispersion standardization per hour
        raw_pred -= np.mean(raw_pred, axis=1, keepdims=True)
        row_std = np.std(raw_pred, axis=1, keepdims=True)
        raw_pred = np.where(row_std > 1e-12, raw_pred / row_std, 0.0)

        # Dual-horizon causal EMA smoothing & slow baseline removal
        fast_ema = self._ewm_np(raw_pred, self.fast_span)
        slow_ema = np.zeros_like(fast_ema)
        slow_ema[1:] = self._ewm_np(fast_ema[:-1], self.slow_span)
        signal = fast_ema - slow_ema

        # Volatility-targeted scaling to stabilize IC STD across regimes
        sq_ema = self._ewm_np(signal ** 2, self.vol_span)
        vol_est = np.sqrt(np.maximum(sq_ema, 1e-8))
        vol_adj = signal / vol_est

        # Cross-sectional unit-L2 normalization with mild tail emphasis
        vol_adj -= np.mean(vol_adj, axis=1, keepdims=True)
        cs_std = np.std(vol_adj, axis=1, keepdims=True)
        z = np.clip(np.where(cs_std > 1e-12, vol_adj / cs_std, 0.0), -2.5, 2.5)
        shaped = np.sign(z) * (np.abs(z) ** 1.2)
        shaped -= np.mean(shaped, axis=1, keepdims=True)
        norms = np.linalg.norm(shaped, axis=1, keepdims=True)
        target_pos = np.where(norms > 1e-12, shaped / norms, 0.0)

        # L1 soft-threshold deadband to suppress fee drag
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
