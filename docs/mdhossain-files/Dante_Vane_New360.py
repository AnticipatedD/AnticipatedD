import warnings
import numpy as np
import pandas as pd
from predictor import Predictor

warnings.filterwarnings("ignore")


class MyPredictor(Predictor):
    """Directional Temporal-Phase Neural Ranker trained directly on differentiable
    cross-sectional Information Coefficient (IC) loss with slow causal filtering
    and L1 deadband position tracking.
    """

    def __init__(self):
        self.W1 = None
        self.b1 = None
        self.W2 = None
        self.b2 = None
        self.W_skip = None
        self.feat_mean = None
        self.feat_std = None
        self.feat_cols = []

        # Architecture & IC-loss optimization hyperparameters
        self.hidden_dim = 28
        self.lr = 0.015
        self.l2_reg = 0.08
        self.epochs = 45
        self.batch_hours = 192
        self.seed = 2026

        # Slow causal temporal filtering & fee-aware execution
        self.fast_span = 185
        self.slow_span = 1850
        self.trade_band = 0.14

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

    def _build_tensor(self, features: pd.DataFrame):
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
        R_med = np.zeros((T, N, n_raw), dtype=np.float64)
        R_long = np.zeros((T, N, n_raw), dtype=np.float64)
        blocks = []

        # 1. Multi-horizon directional ranks & causal velocity
        for k, fcol in enumerate(self.feat_cols):
            raw = features[fcol][tickers].to_numpy(dtype=np.float64)
            raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)

            r0 = self._csrank(raw)
            r_med = self._csrank(self._ewm_np(raw, 144))
            r_long = self._csrank(self._ewm_np(raw, 600))

            R_now[:, :, k] = r0
            R_med[:, :, k] = r_med
            R_long[:, :, k] = r_long

            blocks.append(r0)
            blocks.append(r_med)
            blocks.append(r_long)
            blocks.append(self._csrank(r_med - r_long))  # Persistent trend slope

        # 2. Signed pairwise directional spreads on smoothed horizons (high IC + high novelty)
        for i in range(n_raw):
            for j in range(i + 1, n_raw):
                spread_med = self._csrank(R_med[:, :, i] - R_med[:, :, j])
                blocks.append(spread_med)

        # 3. Signed geometric mean & phase-angle encoding across key feature pairs
        # Preserves sign while creating non-linear curved decision boundaries
        for (i, j) in [(0, 1), (1, 3), (2, 0), (4, 5), (1, 5)]:
            if i < n_raw and j < n_raw:
                diff = R_med[:, :, i] - R_med[:, :, j]
                prod = R_med[:, :, i] * R_med[:, :, j]
                signed_geom = np.sign(diff) * np.sqrt(np.abs(diff * prod) + 1e-12)
                phase = np.arctan2(R_med[:, :, i], R_med[:, :, j] + np.where(R_med[:, :, j] >= 0, 0.25, -0.25))
                blocks.append(self._csrank(signed_geom))
                blocks.append(self._csrank(phase))

        # 4. Cross-sectional consensus alignment (signed projection onto median direction)
        med_profile = np.median(R_med, axis=1, keepdims=True)  # (T, 1, K)
        align_score = np.sum(R_med * med_profile, axis=2)
        blocks.append(self._csrank(align_score))

        X = np.stack(blocks, axis=2)  # (T, N, F)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        return X, tickers, orig_cols, index

    @staticmethod
    def _silu(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sig = 1.0 / (1.0 + np.exp(-np.clip(z, -15.0, 15.0)))
        act = z * sig
        grad = sig * (1.0 + z * (1.0 - sig))
        return act, grad

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _, index = self._build_tensor(features)
        if X is None or len(index) < 50:
            return

        Y = target[tickers].to_numpy(dtype=np.float64)
        valid_rows = np.isfinite(Y).all(axis=1) & (np.std(Y, axis=1) > 1e-12)
        if valid_rows.sum() < 25:
            return

        X_v = X[valid_rows]
        Y_v = Y[valid_rows]
        T_v, N, F = X_v.shape

        # Standardize features across valid training hours
        self.feat_mean = np.mean(X_v, axis=(0, 1), keepdims=True)
        self.feat_std = np.std(X_v, axis=(0, 1), keepdims=True) + 1e-12
        X_norm = np.clip((X_v - self.feat_mean) / self.feat_std, -3.5, 3.5)

        # Normalize targets cross-sectionally to zero mean & unit L2 norm per hour
        # Optimizing dot(p_hat, y_unit) directly maximizes cross-sectional IC!
        Y_rank = self._csrank(Y_v)
        Y_cent = Y_rank - np.mean(Y_rank, axis=1, keepdims=True)
        Y_norm = Y_cent / (np.linalg.norm(Y_cent, axis=1, keepdims=True) + 1e-12)

        rng = np.random.default_rng(self.seed)
        H = self.hidden_dim
        self.W1 = rng.normal(0.0, np.sqrt(1.0 / F), size=(F, H))
        self.b1 = np.zeros((1, 1, H), dtype=np.float64)
        self.W2 = rng.normal(0.0, np.sqrt(1.0 / H) * 0.5, size=(H, 1))
        self.b2 = np.zeros((1, 1, 1), dtype=np.float64)
        self.W_skip = rng.normal(0.0, 0.05 / np.sqrt(F), size=(F, 1))

        params = [self.W1, self.b1, self.W2, self.b2, self.W_skip]
        m_list = [np.zeros_like(p) for p in params]
        v_list = [np.zeros_like(p) for p in params]
        step = 0

        for _ in range(self.epochs):
            perm = rng.permutation(T_v)
            for start in range(0, T_v, self.batch_hours):
                idx = perm[start : start + self.batch_hours]
                Xb = X_norm[idx]  # (B, N, F)
                Yb = Y_norm[idx]  # (B, N)
                B = len(idx)

                # Forward pass: Residual SiLU MLP
                Z1 = np.einsum("bnf,fh->bnh", Xb, self.W1) + self.b1
                A1, dA1 = self._silu(Z1)
                raw_out = (
                    np.einsum("bnh,ho->bno", A1, self.W2)
                    + self.b2
                    + np.einsum("bnf,fo->bno", Xb, self.W_skip)
                )[:, :, 0]  # (B, N)

                # Differentiable cross-sectional cosine-IC normalization
                P_cent = raw_out - np.mean(raw_out, axis=1, keepdims=True)
                p_norm = np.sqrt(np.sum(P_cent ** 2, axis=1, keepdims=True) + 1e-8)
                P_unit = P_cent / p_norm

                # Loss = -mean(sum_n P_unit * Yb) -> Gradient wrt P_unit is -Yb / B
                g_P_unit = -Yb / B
                dot_term = np.sum(g_P_unit * P_unit, axis=1, keepdims=True)
                g_P_cent = (g_P_unit - P_unit * dot_term) / p_norm
                g_raw = g_P_cent - np.mean(g_P_cent, axis=1, keepdims=True)  # (B, N)

                # Backward pass
                g_W_skip = np.einsum("bnf,bn->f", Xb, g_raw)[:, None] + self.l2_reg * self.W_skip
                g_W2 = np.einsum("bnh,bn->h", A1, g_raw)[:, None] + self.l2_reg * self.W2
                g_b2 = np.sum(g_raw, keepdims=True).reshape(1, 1, 1)

                g_A1 = g_raw[:, :, None] * self.W2.T  # (B, N, H)
                g_Z1 = g_A1 * dA1
                g_W1 = np.einsum("bnf,bnh->fh", Xb, g_Z1) + self.l2_reg * self.W1
                g_b1 = np.sum(g_Z1, axis=(0, 1), keepdims=True)

                grads = [g_W1, g_b1, g_W2, g_b2, g_W_skip]
                step += 1
                for p, g, m, v in zip(params, grads, m_list, v_list):
                    m[:] = 0.9 * m + 0.1 * g
                    v[:] = 0.999 * v + 0.001 * (g ** 2)
                    m_hat = m / (1.0 - 0.9 ** step)
                    v_hat = v / (1.0 - 0.999 ** step)
                    p -= self.lr * m_hat / (np.sqrt(v_hat) + 1e-12)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, tickers, orig_cols, index = self._build_tensor(features)
        T, N = len(index), len(tickers)
        if X is None or T == 0 or N == 0 or self.W1 is None:
            return pd.DataFrame(0.0, index=index, columns=orig_cols, dtype=np.float64)

        X_norm = np.clip((X - self.feat_mean) / self.feat_std, -3.5, 3.5)
        Z1 = np.einsum("tnf,fh->tnh", X_norm, self.W1) + self.b1
        A1, _ = self._silu(Z1)
        raw_out = (
            np.einsum("tnh,ho->tno", A1, self.W2)
            + self.b2
            + np.einsum("tnf,fo->tno", X_norm, self.W_skip)
        )[:, :, 0]

# Cross-sectional z-score per timestamp
raw_out -= np.mean(raw_out, axis=1, keepdims=True)
row_std = np.std(raw_out, axis=1, keepdims=True)
z_pred = np.where(row_std > 1e-12, raw_out / row_std, 0.0)
# Slow causal EMA smoothing & trailing baseline removal
fast_ema = self._ewm_np(z_pred, self.fast_span)
slow_ema = np.zeros_like(fast_ema)
slow_ema[1:] = self._ewm_np(fast_ema[:-1], self.slow_span)
signal = fast_ema - slow_ema
# Cross-sectional unit-L2 normalization (keeps concentration low like DVLinear)
signal -= np.mean(signal, axis=1, keepdims=True)
norms = np.linalg.norm(signal, axis=1, keepdims=True)
target_pos = np.where(norms > 1e-12, signal / norms, 0.0)
# L1 soft-threshold deadband to suppress 5bp transaction fee drag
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
