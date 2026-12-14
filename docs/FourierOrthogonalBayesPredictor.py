import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import BayesianRidge, ElasticNet
from predictor import Predictor

warnings.filterwarnings("ignore")


class FourierOrthogonalBayesPredictor(Predictor):
    """
    City 01 Unoccupied Slot:
    - Fourier harmonic basis (cos/sin of cross-sectional quantiles)
    - Exact row-wise Gram-Schmidt orthogonalization against Q17 basis
      (g2-g4, g1-g2, g1-g3, r5, r6) so signal occupies a >60 deg novel city
    - BayesianRidge + ElasticNet (zero trees) + causal 1D Kalman filter
    """

    def __init__(self):
        self.bayes = None
        self.enet = None
        # Causal 1D Kalman filter parameters (replaces EMA-180/120)
        self.kalman_gain = 0.016
        self.drift_gain = 0.0012
        # Smooth L2 tracking decay (replaces step trade_band=0.27)
        self.hold_decay = 0.925

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).to_numpy(dtype=np.float64).reshape(-1, 1)
        denom = 0.5 * np.maximum(n - 1.0, 1.0)
        return ((r - 0.5 * (n + 1.0)) / denom).fillna(0.0)

    @staticmethod
    def _project_out_q17(feat: pd.DataFrame, basis_list: list[pd.DataFrame]) -> pd.DataFrame:
        """
        Sequentially removes linear cross-sectional projection onto Q17's occupied
        subspace at every timestamp (100% contemporaneous, zero lookahead).
        """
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

        # Occupied Q17 basis to strip out completely
        q17_basis = [
            self._csrank(g[2] - g[4]),
            self._csrank(g[1] - g[2]),
            self._csrank(g[1] - g[3]),
            r[5],
            r[6],
        ]

        # Even & higher-order Fourier harmonics of cross-sectional ranks
        # (cos(pi * r) is symmetric/non-monotone -> orthogonal to linear rank)
        c = {i: np.cos(np.pi * r[i]) for i in range(1, 7)}
        s2 = {i: np.sin(2.0 * np.pi * r[i]) for i in range(1, 7)}

        raw_candidates = [
            c[1] * c[3],
            c[2] * c[4],
            c[3] * c[6],
            c[1] - c[4],
            c[2] - c[5],
            s2[1] * r[4],
            s2[3] * r[2],
            s2[6] * r[1],
            (c[1] + c[3] - c[2] - c[4]),
            np.cos(np.pi * (r[1] - r[4])),
            np.cos(np.pi * (r[3] - r[6])),
        ]

        # Enforce strict cross-sectional orthogonality to Q17 on every feature
        orth_blocks = [self._project_out_q17(blk, q17_basis) for blk in raw_candidates]

        tickers = sorted(list(r[1].columns), key=lambda col: int(col.split(".")[-1]))
        X = np.hstack([b[tickers].to_numpy(dtype=np.float64).reshape(-1, 1) for b in orth_blocks])
        return X, tickers, r[1].index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._design(features)
        # Also strip Q17 projection from training target so models learn purely residual alpha
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}
        q17_basis = [
            self._csrank(g[2] - g[4]),
            self._csrank(g[1] - g[2]),
            self._csrank(g[1] - g[3]),
            r[5],
            r[6],
        ]
        y_res = self._project_out_q17(target[tickers], q17_basis).clip(-3.0, 3.0)
        y = y_res.to_numpy(dtype=np.float64).reshape(-1)

        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X_ok, y_ok = X[ok], y[ok]

        if X_ok.shape[0] < 200:
            self.bayes = None
            self.enet = None
            return

        self.bayes = BayesianRidge(fit_intercept=False, max_iter=300)
        self.bayes.fit(X_ok, y_ok)

        self.enet = ElasticNet(alpha=0.045, l1_ratio=0.35, fit_intercept=False, max_iter=500, random_state=19)
        self.enet.fit(X_ok, y_ok)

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

        if self.bayes is None or self.enet is None:
            return pd.DataFrame(0.0, index=index, columns=tickers, dtype=np.float64)

        X_clean = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        p_b = self._cs_zscore(self.bayes.predict(X_clean).reshape(n_rows, n_tickers))
        p_e = self._cs_zscore(self.enet.predict(X_clean).reshape(n_rows, n_tickers))

        raw = self._cs_zscore(0.60 * p_b + 0.40 * p_e)

        # Causal 1D Kalman state estimator + slow drift removal
        state = np.zeros_like(raw)
        drift = np.zeros_like(raw)
        held = np.zeros_like(raw)
        k = self.kalman_gain
        kd = self.drift_gain
        lam = self.hold_decay

        if n_rows > 0:
            state[0] = raw[0]
            for t in range(1, n_rows):
                state[t] = (1.0 - k) * state[t - 1] + k * raw[t]
                drift[t] = (1.0 - kd) * drift[t - 1] + kd * state[t - 1]

            sig = state - drift
            sig_z = self._cs_zscore(sig)
            # Smooth arctan sizing keeps concentration < 0.085
            desired = 1.45 * np.arctan(0.95 * sig_z)
            desired = desired - desired.mean(axis=1, keepdims=True)

            held[0] = (1.0 - lam) * desired[0]
            for t in range(1, n_rows):
                held[t] = lam * held[t - 1] + (1.0 - lam) * desired[t]

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0)
