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


class MyPredictor(Predictor):
    def __init__(self):
        self.x_mean = None
        self.x_std = None
        self.w_full = None
        self.w_orth = None

        # Multi-horizon causal exponential FIRs (all < 1yr for exact row-pad invariance)
        self.med_win = 720
        self.med_span = 190.0
        self.slow_win = 1700
        self.slow_span = 520.0
        self.base_win = 2600
        self.base_span = 3200.0

        self.trade_band = 0.025
        self.deadband_leak = 0.025

    @staticmethod
    def _demean(df: pd.DataFrame) -> pd.DataFrame:
        return df.sub(df.mean(axis=1), axis=0).fillna(0.0)

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).values.reshape(-1, 1)
        return ((r - 0.5 * (n + 1.0)) / (0.5 * np.maximum(n - 1.0, 1.0))).fillna(0.0)

    @staticmethod
    def _winsor_z(df: pd.DataFrame) -> pd.DataFrame:
        mean = df.mean(axis=1)
        std = df.std(axis=1).replace(0.0, np.nan)
        return df.sub(mean, axis=0).div(std, axis=0).fillna(0.0).clip(-2.5, 2.5)

    @staticmethod
    def _causal_exp_fir(df: pd.DataFrame, win_len: int, span: float) -> pd.DataFrame:
        arr = np.asarray(df.values, dtype=np.float64)
        n_rows, n_cols = arr.shape
        if n_rows == 0:
            return df.copy()
        alpha = 2.0 / (span + 1.0)
        weights = (1.0 - alpha) ** np.arange(win_len, dtype=np.float64)
        weights /= weights.sum()
        k_max = min(n_rows, win_len)
        cum_w = np.cumsum(weights[:k_max])
        cum_w = np.where(cum_w > 1e-12, cum_w, 1.0)

        out = np.zeros_like(arr, dtype=np.float64)
        for c in range(n_cols):
            conv = np.convolve(arr[:, c], weights, mode="full")[:n_rows]
            conv[:k_max] /= cum_w
            out[:, c] = conv
        return pd.DataFrame(out, index=df.index, columns=df.columns)

    @staticmethod
    def _orthonormalize_3d(basis_list: list[np.ndarray]) -> list[np.ndarray]:
        ortho = []
        for arr in basis_list:
            v = arr - arr.mean(axis=1, keepdims=True)
            for q in ortho:
                v = v - np.sum(v * q, axis=1, keepdims=True) * q
            norm = np.sqrt(np.sum(v * v, axis=1, keepdims=True))
            q = np.where(norm > 1e-10, v / np.where(norm > 1e-10, norm, 1.0), 0.0)
            ortho.append(q)
        return ortho

    @staticmethod
    def _project_out_3d(arr: np.ndarray, ortho_basis: list[np.ndarray]) -> np.ndarray:
        res = arr - arr.mean(axis=1, keepdims=True)
        for q in ortho_basis:
            res = res - np.sum(res * q, axis=1, keepdims=True) * q
        return res - res.mean(axis=1, keepdims=True)

    @staticmethod
    def _fit_huber_ridge(Z: np.ndarray, y_vec: np.ndarray, alpha: float) -> np.ndarray:
        n_feat = Z.shape[1]
        reg = alpha * np.eye(n_feat, dtype=np.float64)
        w = np.linalg.solve(Z.T @ Z + reg, Z.T @ y_vec)
        for _ in range(3):
            res = y_vec - Z @ w
            med_abs = float(np.median(np.abs(res)))
            delta = max(1.35 * 1.4826 * med_abs, 1e-4)
            abs_r = np.abs(res)
            wt = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-9))
            Zw = Z * wt[:, None]
            w = np.linalg.solve(Zw.T @ Z + reg, Z.T @ (wt * y_vec))
        return w

    def _design(self, features: pd.DataFrame):
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        tickers = sorted(g[1].columns, key=lambda c: int(c.split(".")[-1]))
        index = g[1].index

        if len(index) == 0:
            return np.empty((0, 9), dtype=np.float64), [], tickers, index

        r = {i: self._csrank(g[i][tickers]) for i in range(1, 7)}
        z = {i: self._winsor_z(g[i][tickers]) for i in range(1, 7)}
        t = {i: np.tanh(0.75 * z[i]) for i in range(1, 7)}

        # Subspace occupied by Q18 (to steer away from both in training and post-FIR)
        q18_raw = [
            self._csrank(g[2][tickers] - g[4][tickers]).values,
            self._csrank(g[1][tickers] - g[2][tickers]).values,
            (0.55 * r[5] + 0.65 * r[6]).values,
        ]

        # 9 simple, interpretable formulaic cross-sectional alphas (contemporaneous only)
        alphas = [
            self._csrank(z[3] - z[5]),
            self._csrank(z[4] - z[6]),
            self._csrank(z[1] - z[6]),
            np.sign(r[3] - r[5]) * np.sqrt((r[3] - r[5]).abs() * r[6].abs()),
            np.sign(r[1] - r[4]) * np.sqrt((r[1] - r[4]).abs() * r[3].abs()),
            self._demean(t[1] * t[4]),
            self._demean(t[3] * t[6]),
            self._demean((r[3] ** 2 - 1.0 / 3.0) * r[5]),
            self._demean((z[1] - 1.7320508 * r[1]) * r[4]),
        ]

        X = np.hstack([self._demean(a).values.reshape(-1, 1) for a in alphas])
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        return X, q18_raw, tickers, index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, q18_raw, tickers, _ = self._design(features)
        if X.shape[0] == 0:
            return

        y_arr = target[tickers].values
        y_clean = np.nan_to_num(y_arr, nan=0.0, posinf=0.0, neginf=0.0)
        q18_ortho = self._orthonormalize_3d(q18_raw)
        y_orth_arr = self._project_out_3d(y_clean, q18_ortho)

        y_flat = y_arr.reshape(-1)
        y_orth_flat = y_orth_arr.reshape(-1)
        ok = np.isfinite(y_flat) & np.isfinite(y_orth_flat) & np.isfinite(X).all(axis=1)
        X_ok = X[ok]
        if X_ok.shape[0] < 10:
            return

        self.x_mean = X_ok.mean(axis=0, keepdims=True)
        std = X_ok.std(axis=0, keepdims=True)
        self.x_std = np.where(std < 1e-8, 1.0, std)
        Z = np.clip((X_ok - self.x_mean) / self.x_std, -5.0, 5.0)

        alpha = max(0.020 * Z.shape[0], 300.0)
        self.w_full = self._fit_huber_ridge(Z, y_flat[ok], alpha)
        self.w_orth = self._fit_huber_ridge(Z, y_orth_flat[ok], alpha)

    def _causal_multihorizon(self, df: pd.DataFrame) -> pd.DataFrame:
        fir_med = self._causal_exp_fir(df, self.med_win, self.med_span)
        fir_slow = self._causal_exp_fir(df, self.slow_win, self.slow_span)
        blended = 0.45 * fir_med + 0.55 * fir_slow
        fir_base = self._causal_exp_fir(blended.shift(1).fillna(0.0), self.base_win, self.base_span)
        return self._demean(blended - 0.85 * fir_base)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, q18_raw, tickers, index = self._design(features)
        orig_cols = list(features["Feature.1"].columns)
        n_tickers = len(tickers)

        if (
            len(index) == 0
            or self.w_full is None
            or self.w_orth is None
            or self.x_mean is None
            or self.x_std is None
        ):
            return pd.DataFrame(0.0, index=index, columns=orig_cols)

        Z = np.clip((X - self.x_mean) / self.x_std, -5.0, 5.0)
        raw_full = (Z @ self.w_full).reshape(-1, n_tickers)
        raw_orth = (Z @ self.w_orth).reshape(-1, n_tickers)

        df_full = self._demean(pd.DataFrame(raw_full, index=index, columns=tickers))
        df_orth = self._demean(pd.DataFrame(raw_orth, index=index, columns=tickers))

        z_full = df_full.div(df_full.std(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0)
        z_orth = df_orth.div(df_orth.std(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0)
        pred = self._demean(0.20 * z_full + 0.80 * z_orth)

        # Multi-horizon causal decay (cuts turnover while capturing multi-day drift)
        signal_df = self._causal_multihorizon(pred)

        # Post-FIR orthogonal guard against Q18 subspace at matching timescales
        q18_filtered = [
            self._causal_multihorizon(pd.DataFrame(q, index=index, columns=tickers)).values
            for q in q18_raw
        ]
        q18_basis = self._orthonormalize_3d(q18_filtered)
        sig_orth = self._project_out_3d(signal_df.values, q18_basis)
        guarded = 0.80 * sig_orth + 0.20 * signal_df.values
        signal = self._demean(pd.DataFrame(guarded, index=index, columns=tickers))

        # Rank-stabilized + tanh portfolio weights normalized to L1 = 1
        row_rms = np.sqrt((signal ** 2).mean(axis=1)).replace(0.0, np.nan)
        ref_rms = row_rms.rolling(window=720, min_periods=1).mean().replace(0.0, np.nan)
        denom = (0.40 * row_rms + 0.60 * ref_rms).replace(0.0, np.nan)
        z_sig = signal.div(denom, axis=0).fillna(0.0)

        smooth_core = np.tanh(0.75 * z_sig)
        rank_core = self._csrank(signal)
        shaped = self._demean(0.70 * smooth_core + 0.30 * rank_core)

        l1_norm = shaped.abs().sum(axis=1).replace(0.0, np.nan)
        target_pos = shaped.div(l1_norm, axis=0).fillna(0.0)

        # Leaky causal hysteresis on L1=1 weights
        arr = np.asarray(target_pos.values, dtype=np.float64)
        n_rows = arr.shape[0]
        held = arr.copy()
        if n_rows > 3:
            curr = arr[0].copy()
            band = self.trade_band
            leak = self.deadband_leak
            for t in range(1, n_rows):
                diff = arr[t] - curr
                move = np.sign(diff) * np.maximum(np.abs(diff) - band, 0.0)
                curr = curr + move + leak * (diff - move)
                held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)[orig_cols]
        return -self._demean(out)  # sign reversed
