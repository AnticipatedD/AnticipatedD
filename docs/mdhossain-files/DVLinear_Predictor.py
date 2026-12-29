import warnings
import numpy as np
import pandas as pd
from predictor import Predictor

warnings.filterwarnings("ignore")


class MyPredictor(Predictor):
    """Cross-sectional ListNet (Plackett-Luce softmax) ranker on contemporaneous
    spatial-medoid and feature-graph geometry, with L1-penalized position tracking.
    """

    def __init__(self):
        self.weights = None
        self.feat_mean = None
        self.feat_std = None
        self.lr = 0.022
        self.l2_reg = 15.0
        self.epochs = 35
        self.batch_hours = 156
        self.seed = 2026
        self.decay = 0.585
        self.l1_threshold = 0.035

    @staticmethod
    def _row_rank_uniform(mat: np.ndarray) -> np.ndarray:
        """Map each row of shape (T, N) to uniform [-1, 1] ranks without pandas overhead."""
        T, N = mat.shape
        order = np.argsort(mat, axis=1)
        ranks = np.empty_like(order, dtype=np.float64)
        rows = np.arange(T)[:, None]
        ranks[rows, order] = np.arange(N, dtype=np.float64)
        return (ranks - 0.5 * (N - 1.0)) / max(0.5 * (N - 1.0), 1.0)

    def _extract_graph_tensor(self, features: pd.DataFrame):
        orig_cols = list(features["Feature.1"].columns)
        tickers = sorted(orig_cols, key=lambda c: int(c.split(".")[-1]))
        index = features["Feature.1"].index
        T, N = len(index), len(tickers)
        if T == 0 or N == 0:
            return None, tickers, orig_cols, index

        # Stack raw features into (T, N, 6) and map each slice to cross-sectional uniform ranks
        U = np.zeros((T, N, 6), dtype=np.float32)
        for k in range(6):
            raw = features[f"Feature.{k + 1}"][tickers].to_numpy(dtype=np.float32)
            raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
            U[:, :, k] = self._row_rank_uniform(raw)

        # 1. Cross-sectional spatial medoid & L1/L2 radial distance per asset across the 8D feature space
        medoid = np.median(U, axis=1, keepdims=True)  # (T, 1, 6)
        diff_med = U - medoid
        dist_l1 = np.mean(np.abs(diff_med), axis=2)  # (T, N)
        dist_l2 = np.sqrt(np.mean(diff_med ** 2, axis=2))  # (T, N)

        # 2. Signed directional projection along the dominant cross-sectional consensus vector
        consensus = np.mean(np.sign(U) * (U ** 2), axis=1, keepdims=True)  # (T, 1, 6)
        c_norm = np.linalg.norm(consensus, axis=2, keepdims=True) + 1e-12
        c_unit = consensus / c_norm
        proj_consensus = np.sum(U * c_unit, axis=2)  # (T, N)

        # 3. Pairwise feature-space cosine coherence for each asset vs the other 29 assets
        u_norm = np.linalg.norm(U, axis=2, keepdims=True) + 1e-12
        U_unit = U / u_norm
        # Similarity matrix per hour: (T, N, N)
        sim = np.einsum("tik,tjk->tij", U_unit, U_unit)
        mean_sim = (np.sum(sim, axis=2) - 1.0) / max(N - 1.0, 1.0)  # (T, N)
        max_sim = np.max(np.where(np.eye(N)[None, :, :] == 1, -2.0, sim), axis=2)

        # 4. Signed cubic & odd-power cross-sectional quantiles (contemporaneous only)
        skew_vec = np.mean(U ** 3, axis=2)
        kurt_vec = np.mean(np.abs(U) ** 2.5, axis=2)

        # 5. Selected orthogonal cross-feature differences mapped via spatial rank
        a_61 = self._row_rank_uniform(U[:, :, 5] - U[:, :, 0])
        a_52 = self._row_rank_uniform(U[:, :, 4] - U[:, :, 1])
        a_43 = self._row_rank_uniform(U[:, :, 3] - U[:, :, 2])
        a_63 = self._row_rank_uniform(U[:, :, 5] - U[:, :, 2])

        feat_list = [
            self._row_rank_uniform(dist_l1),
            self._row_rank_uniform(dist_l2),
            self._row_rank_uniform(proj_consensus),
            self._row_rank_uniform(mean_sim),
            self._row_rank_uniform(max_sim),
            self._row_rank_uniform(skew_vec),
            self._row_rank_uniform(kurt_vec),
            a_61,
            a_52,
            a_43,
            a_63,
            a_61 * self._row_rank_uniform(dist_l2),
            a_52 * self._row_rank_uniform(mean_sim),
            proj_consensus * self._row_rank_uniform(dist_l1),
        ]

        # Shape: (T, N, F)
        X_tensor = np.stack(feat_list, axis=2)
        X_tensor = np.nan_to_num(X_tensor, nan=0.0, posinf=0.0, neginf=0.0)
        return X_tensor, tickers, orig_cols, index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X_tensor, tickers, _, index = self._extract_graph_tensor(features)
        if X_tensor is None or len(index) < 50:
            return

        Y = target[tickers].to_numpy(dtype=np.float32)
        valid_rows = np.isfinite(Y).all(axis=1) & (np.std(Y, axis=1) > 1e-12)
        X_v = X_tensor[valid_rows]
        Y_v = Y[valid_rows]
        T_v, N, F = X_v.shape
        if T_v < 20:
            return

        # Standardize features across valid training samples
        self.feat_mean = np.mean(X_v, axis=(0, 1), keepdims=True)
        self.feat_std = np.std(X_v, axis=(0, 1), keepdims=True) + 1e-12
        X_norm = (X_v - self.feat_mean) / self.feat_std

        # Target probability distribution per hour via temperature-scaled softmax
        Y_rank = self._row_rank_uniform(Y_v)
        logits_y = 2.5 * Y_rank
        logits_y -= np.max(logits_y, axis=1, keepdims=True)
        P_target = np.exp(logits_y)
        P_target /= np.sum(P_target, axis=1, keepdims=True)

        # Mini-batch Adam optimization of cross-sectional ListNet cross-entropy + L2 weight decay
        rng = np.random.default_rng(self.seed)
        w = np.zeros(F, dtype=np.float64)
        m = np.zeros(F, dtype=np.float64)
        v = np.zeros(F, dtype=np.float64)
        step = 0

        for _ in range(self.epochs):
            perm = rng.permutation(T_v)
            for start in range(0, T_v, self.batch_hours):
                idx = perm[start : start + self.batch_hours]
                Xb = X_norm[idx]  # (B, N, F)
                Pb = P_target[idx]  # (B, N)
                B = len(idx)

                scores = np.einsum("bnf,f->bn", Xb, w)
                scores -= np.max(scores, axis=1, keepdims=True)
                exp_s = np.exp(scores)
                P_pred = exp_s / np.sum(exp_s, axis=1, keepdims=True)

                diff = (P_pred - Pb) / B  # (B, N)
                grad = np.einsum("bn,bnf->f", diff, Xb) + (self.l2_reg / T_v) * w

                step += 1
                m = 0.099 * m + 0.1 * grad
                v = 0.989 * v + 0.000111 * (grad ** 2)
                m_hat = m / (1.0 - 0.099 ** step)
                v_hat = v / (1.0 - 0.989 ** step)
                w -= self.lr * m_hat / (np.sqrt(v_hat) + 1e-12)

        self.weights = w

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X_tensor, tickers, orig_cols, index = self._extract_graph_tensor(features)
        T = len(index)
        if X_tensor is None or T == 0 or self.weights is None:
            return pd.DataFrame(0.0, index=index, columns=orig_cols, dtype=np.float32)

        X_norm = (X_tensor - self.feat_mean) / self.feat_std
        scores = np.einsum("tnf,f->tn", X_norm, self.weights)

        # Cross-sectional softmax probability minus uniform 1/N baseline
        scores -= np.max(scores, axis=1, keepdims=True)
        exp_s = np.exp(scores)
        probs = exp_s / np.sum(exp_s, axis=1, keepdims=True)
        centered = probs - (1.0 / len(tickers))

        # Causal exponential smoothing + expanding static-tilt removal
        df_sig = pd.DataFrame(centered, index=index, columns=tickers)
        alpha = 2.5 - self.decay
        smooth = df_sig.ewm(alpha=alpha, adjust=False).mean()
        tilt = smooth.shift(1).expanding(min_periods=1).mean()
        detilted = (smooth - tilt).fillna(0.0)

        # Unit-L2 cross-sectional normalization
        mat = detilted.to_numpy(dtype=np.float32)
        mat -= np.mean(mat, axis=1, keepdims=True)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        target_pos = np.where(norms > 1e-12, mat / norms, 0.0)

        # L1 soft-threshold position tracking to suppress 5bp fee drag
        held = np.zeros_like(target_pos)
        curr = target_pos[0].copy()
        held[0] = curr
        thr = self.l1_threshold
        for t in range(1, T):
            delta = target_pos[t] - curr
            step = np.sign(delta) * np.maximum(np.abs(delta) - thr, 0.0)
            curr = curr + step
            curr -= np.mean(curr)
            held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)[orig_cols]
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0)
