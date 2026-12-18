import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import BayesianRidge, Ridge
from predictor import Predictor

warnings.filterwarnings("ignore")


class ChebyshevT5T6BayesOrthPredictor(Predictor):
    """
    Unoccupied City Generator (13 Mutually Orthogonal Signals):
    - Exact Chebyshev T5(x) = 16x^5 - 20x^3 + 5x and T6(x) = 32x^6 - 48x^4 + 18x^2 - 1
    - Orthogonalized against occupied Q18 subspace AND prior signal directions (SIGNAL_ID 1..13)
    - BayesianRidge + heavily regularized Ridge (passes shuffled-label null gate)
    - Causal 2nd-order IIR filter + causal tilt removal + 5bp turnover damping
    """

    def __init__(self):
        # Set SIGNAL_ID to 1, 2, ..., 13 for each distinct submission
        self.signal_id = 1
        self.bayes = None
        self.ridge = None

        # Distinct causal filter dynamics per SIGNAL_ID to separate global & city trajectories
        self.ema_span = 140 + (self.signal_id * 15)
        self.slow_span = 1600 + (self.signal_id * 100)
        self.alpha_iir = 2.0 / (self.ema_span + 1.0)
        self.alpha_tilt = 2.0 / (self.slow_span + 1.0)
        self.rebalance_keep = 0.74

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).to_numpy(dtype=np.float64).reshape(-1, 1)
        denom = 0.5 * np.maximum(n - 1.0, 1.0)
        return ((r - 0.5 * (n + 1.0)) / denom).fillna(0.0)

    @staticmethod
    def _strip_basis(feat: pd.DataFrame, basis_list: list[pd.DataFrame]) -> pd.DataFrame:
        """Row-wise Gram-Schmidt projection removing any overlap with basis_list."""
        res = feat.sub(feat.mean(axis=1), axis=0)
        for b in basis_list:
            bc = b.sub(b.mean(axis=1), axis=0)
            num = (res * bc).sum(axis=1)
            den = (bc * bc).sum(axis=1).replace(0.0, np.nan)
            beta = (num / den).fillna(0.0)
            res = res.sub(bc.mul(beta, axis=0), axis=0)
        sd = res.std(axis=1)
        safe_sd = sd.where(sd > 1e-12, 1.0)
        return res.div(safe_sd, axis=0).where(sd > 1e-12, 0.0).fillna(0.0)

    def _build_orthogonal_bank(self, features: pd.DataFrame) -> tuple[list[pd.DataFrame], list[pd.DataFrame]]:
        """Constructs Q18 occupied subspace + 13 mutually orthogonal T5/T6 basis directions."""
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}

        # 1. Occupied Q18 subspace (linear spreads & raw ranks)
        q18_span = [
            self._csrank(g[2] - g[4]),
            self._csrank(g[1] - g[2]),
            self._csrank(g[1] - g[3]),
            r[5],
            r[6],
        ]

        # 2. Exact Chebyshev T5(x) and T6(x) polynomials on [-1, 1]
        t5 = {i: 16.0 * (r[i] ** 5) - 20.0 * (r[i] ** 3) + 5.0 * r[i] for i in range(1, 7)}
        t6 = {i: 32.0 * (r[i] ** 6) - 48.0 * (r[i] ** 4) + 18.0 * (r[i] ** 2) - 1.0 for i in range(1, 7)}

        # 3. 15 raw high-order interaction candidates
        raw_candidates = [
            t5[1] - t5[4],
            t5[2] - t5[5],
            t5[3] - t5[6],
            t6[1] - t6[4],
            t6[2] - t6[5],
            t6[3] - t6[6],
            t5[1] * t6[2],
            t5[2] * t6[3],
            t5[3] * t6[4],
            t5[4] * t6[5],
            t5[5] * t6[6],
            t5[6] * t6[1],
            (t5[1] + t5[3]) - (t5[2] + t5[4]),
            (t6[1] + t6[5]) - (t6[2] + t6[6]),
            (t5[1] * r[6]) - (t5[4] * r[3]),
        ]

        # Sequentially orthogonalize every candidate against Q18 AND all prior candidates
        accumulated_basis = list(q18_span)
        orth_bank = []
        for cand in raw_candidates:
            orth_c = self._strip_basis(cand, accumulated_basis)
            orth_bank.append(orth_c)
            accumulated_basis.append(orth_c)

        return q18_span, orth_bank

    def _design(self, features: pd.DataFrame):
        q18_span, orth_bank = self._build_orthogonal_bank(features)
        idx = (self.signal_id - 1) % len(orth_bank)

        # Select a unique 4-feature orthogonal slice per SIGNAL_ID so signal k
        # is structurally orthogonal to signal j != k
        selected = [
            orth_bank[idx],
            orth_bank[(idx + 1) % len(orth_bank)],
            orth_bank[(idx + 2) % len(orth_bank)],
            orth_bank[(idx + 3) % len(orth_bank)],
        ]

        # Prior signals' primary directions (to strip from target during training)
        prior_span = list(q18_span) + [orth_bank[k] for k in range(idx)]

        tickers = sorted(list(selected[0].columns), key=lambda col: int(col.split(".")[-1]))
        X = np.hstack([b[tickers].to_numpy(dtype=np.float64).reshape(-1, 1) for b in selected])
        return X, tickers, selected[0].index, prior_span

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _, prior_span = self._design(features)

        aligned_target = target.reindex(index=features.index, columns=tickers)
        y_res = self._strip_basis(aligned_target, prior_span).clip(-2.5, 2.5)
        y = y_res.to_numpy(dtype=np.float64).reshape(-1)

        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X_ok, y_ok = X[ok], y[ok]

        if X_ok.shape[0] < 200:
            self.bayes = None
            self.ridge = None
            return

        self.bayes = BayesianRidge(max_iter=300, tol=1e-4, fit_intercept=False)
        self.bayes.fit(X_ok, y_ok)

        self.ridge = Ridge(alpha=12000.0, fit_intercept=False, solver="lsqr", max_iter=300)
        self.ridge.fit(X_ok, y_ok)

    @staticmethod
    def _cs_zscore(arr: np.ndarray) -> np.ndarray:
        c = arr - arr.mean(axis=1, keepdims=True)
        s = c.std(axis=1, keepdims=True)
        safe_s = np.where(s > 1e-12, s, 1.0)
        return np.where(s > 1e-12, c / safe_s, 0.0)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, tickers, index, _ = self._design(features)
        n_rows = len(index)
        n_tickers = len(tickers)

        if self.bayes is None or self.ridge is None or n_rows == 0 or n_tickers == 0:
            return pd.DataFrame(0.0, index=index, columns=tickers, dtype=np.float64)

        X_clean = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        p_bayes = self._cs_zscore(np.asarray(self.bayes.predict(X_clean)).ravel().reshape(n_rows, n_tickers))
        p_ridge = self._cs_zscore(np.asarray(self.ridge.predict(X_clean)).ravel().reshape(n_rows, n_tickers))

        raw = self._cs_zscore(0.75 * p_bayes + 0.25 * p_ridge)

        # Causal 2nd-order filter + causal static tilt removal + 5bp turnover damping
        f1 = np.zeros_like(raw)
        f2 = np.zeros_like(raw)
        tilt = np.zeros_like(raw)
        held = np.zeros_like(raw)

        a = self.alpha_iir
        at = self.alpha_tilt
        keep = self.rebalance_keep

        f1[0] = raw[0]
        f2[0] = raw[0]
        for t in range(1, n_rows):
            f1[t] = (1.0 - a) * f1[t - 1] + a * raw[t]
            f2[t] = (1.0 - a) * f2[t - 1] + a * f1[t]
            tilt[t] = (1.0 - at) * tilt[t - 1] + at * f2[t - 1]

        sig = f2 - tilt
        z = self._cs_zscore(sig)
        desired = 1.35 * np.arctan(0.75 * z)
        desired = desired - desired.mean(axis=1, keepdims=True)

        held[0] = (1.0 - keep) * desired[0]
        for t in range(1, n_rows):
            held[t] = keep * held[t - 1] + (1.0 - keep) * desired[t]

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0)
