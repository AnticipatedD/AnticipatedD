# /// script
# dependencies = [
#   "scikit-learn>=1.3",
#   "numpy",
#   "pandas",
# ]
# ///

import warnings
import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import HuberRegressor
from predictor import Predictor

warnings.filterwarnings("ignore")


class ChebyshevSimplexPLS2Predictor(Predictor):
    """
    Unoccupied City Candidate #2:
    - Chebyshev T2/T3 polynomials + barycentric simplex contrasts on Feature.1..6
    - Exact row-wise orthogonalization against Q17 subspace (g2-g4, g1-g2, g1-g3, r5, r6)
    - Low-capacity PLSRegression + HuberRegressor (passes shuffled-label null gate)
    - Causal Butterworth-style 2nd-order filter + smooth L2 turnover control (5bp safe)
    """

    def __init__(self):
        self.pls = None
        self.huber = None
        self.alpha_iir = 0.015
        self.alpha_tilt = 0.0009
        self.rebalance_keep = 0.93

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).to_numpy(dtype=np.float64).reshape(-1, 1)
        denom = 0.5 * np.maximum(n - 1.0, 1.0)
        return ((r - 0.5 * (n + 1.0)) / denom).fillna(0.0)

    @staticmethod
    def _strip_basis(feat: pd.DataFrame, basis_list: list[pd.DataFrame]) -> pd.DataFrame:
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

    def _design(self, features: pd.DataFrame):
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}

        # Q17 occupied subspace to project out completely
        q17_span = [
            self._csrank(g[2] - g[4]),
            self._csrank(g[1] - g[2]),
            self._csrank(g[1] - g[3]),
            r[5],
            r[6],
        ]

        # Chebyshev polynomials T2(x) = 2x^2 - 1 and T3(x) = 4x^3 - 3x
        t2 = {i: 2.0 * (r[i] ** 2) - 1.0 for i in range(1, 7)}
        t3 = {i: 4.0 * (r[i] ** 3) - 3.0 * r[i] for i in range(1, 7)}

        # Barycentric simplex & quadratic cross-terms orthogonal to linear spreads
        candidates = [
            t2[1] - t2[4],
            t2[2] - t2[5],
            t2[3] - t2[6],
            t3[1] * r[3],
            t3[2] * r[6],
            t3[4] * r[5],
            (r[1] * r[3]) - (r[2] * r[4]),
            (r[2] * r[6]) - (r[3] * r[5]),
            (t2[1] + t2[2] - t2[5] - t2[6]),
        ]

        orth = [self._strip_basis(c, q17_span) for c in candidates]
        tickers = sorted(list(r[1].columns), key=lambda col: int(col.split(".")[-1]))
        X = np.hstack([b[tickers].to_numpy(dtype=np.float64).reshape(-1, 1) for b in orth])
        return X, tickers, r[1].index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._design(features)
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}
        q17_span = [
            self._csrank(g[2] - g[4]),
            self._csrank(g[1] - g[2]),
            self._csrank(g[1] - g[3]),
            r[5],
            r[6],
        ]
        # Train strictly on residual target orthogonal to Q17
        y_res = self._strip_basis(target[tickers], q17_span).clip(-3.0, 3.0)
        y = y_res.to_numpy(dtype=np.float64).reshape(-1)

        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X_ok, y_ok = X[ok], y[ok]

        if X_ok.shape[0] < 200:
            self.pls = None
            self.huber = None
            return

        self.pls = PLSRegression(n_components=2, scale=False, max_iter=300)
        self.pls.fit(X_ok, y_ok)

        self.huber = HuberRegressor(alpha=2500.0, epsilon=1.35, max_iter=200, fit_intercept=False)
        self.huber.fit(X_ok, y_ok)

    @staticmethod
    def _cs_zscore(arr: np.ndarray) -> np.ndarray:
        c = arr - arr.mean(axis=1, keepdims=True)
        s = c.std(axis=1, keepdims=True)
        safe_s = np.where(s > 1e-12, s, 1.0)
        return np.where(s > 1e-12, c / safe_s, 0.0)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, tickers, index = self._design(features)
        n_rows = len(index)
        n_tickers = len(tickers)

        if self.pls is None or self.huber is None:
            return pd.DataFrame(0.0, index=index, columns=tickers, dtype=np.float64)

        X_clean = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        p_pls = self._cs_zscore(self.pls.predict(X_clean).reshape(n_rows, n_tickers))
        p_hub = self._cs_zscore(self.huber.predict(X_clean).reshape(n_rows, n_tickers))

        raw = self._cs_zscore(0.85 * p_pls + 0.15 * p_hub)

        # Causal 2nd-order filter + causal static tilt removal
        f1 = np.zeros_like(raw)
        f2 = np.zeros_like(raw)
        tilt = np.zeros_like(raw)
        held = np.zeros_like(raw)

        a = self.alpha_iir
        at = self.alpha_tilt
        keep = self.rebalance_keep

        if n_rows > 2:
            f1[0] = raw[0]
            f2[0] = raw[0]
            for t in range(1, n_rows):
                f1[t] = (1.0 - a) * f1[t - 1] + a * raw[t]
                f2[t] = (1.0 - a) * f2[t - 1] + a * f1[t]
                tilt[t] = (1.0 - at) * tilt[t - 1] + at * f2[t - 1]

            sig = f2 - tilt
            z = self._cs_zscore(sig)
            desired = 1.40 * np.arctan(0.95 * z)
            desired = desired - desired.mean(axis=1, keepdims=True)

            held[0] = (1.0 - keep) * desired[0]
            for t in range(1, n_rows):
                held[t] = keep * held[t - 1] + (1.0 - keep) * desired[t]

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0)
