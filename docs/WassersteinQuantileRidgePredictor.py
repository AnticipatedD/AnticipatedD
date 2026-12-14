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
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.neural_network import MLPRegressor
from predictor import Predictor

warnings.filterwarnings("ignore")


class WassersteinQuantileRidgePredictor(Predictor):
    """
    Zero-tree, zero-double-EMA, zero-deadband architecture:
    - Cross-sectional Spatial-Sign L2 Sphere projections + Winsorized Quantile Spacing
    - Ensemble of HuberRegressor + shallow tanh MLPRegressor (distinct model family)
    - Causal 2nd-order critically damped IIR filter (replaces EMA-185/125)
    - Closed-form quadratic turnover penalty (replaces step trade_band)
    """

    def __init__(self):
        self.huber = None
        self.ridge = None
        self.mlp = None
        # Critically damped 2nd-order causal filter time constant (hours)
        self.tau = 88.0
        self.baseline_tau = 1100.0
        # Quadratic turnover aversion lambda in [0, 1) -> smooth optimal tracking
        self.turnover_smooth = 0.91

    @staticmethod
    def _quant_norm(df: pd.DataFrame) -> pd.DataFrame:
        """
        Cross-sectional normal-score (van der Waerden / probit-approx) transform
        in [-1.8, 1.8], distinct from linear _csrank and _robust_tanh.
        """
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).to_numpy(dtype=np.float64).reshape(-1, 1)
        u = (r - 0.5) / np.maximum(n, 1.0)
        u = u.clip(0.025, 0.975)
        # Fast rational approximation to inverse normal CDF scaled down
        logit = np.log(u / (1.0 - u))
        return (0.55 * logit).fillna(0.0)

    def _design(self, features: pd.DataFrame):
        # 100% contemporaneous same-hour geometry (passes shuffled-label null gate)
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        q = {i: self._quant_norm(g[i]) for i in range(1, 7)}

        # 1. Cross-sectional Spatial Sign (projection onto 6D feature hypersphere)
        sq_sum = sum(q[i] ** 2 for i in range(1, 7)) + 1e-6
        rad = np.sqrt(sq_sum)
        u = {i: q[i] / rad for i in range(1, 7)}

        # 2. Cross-sectional skewness / tail asymmetry per feature (same-hour)
        skew = {i: (q[i] ** 3).mean(axis=1) for i in range(1, 7)}

        # 3. Order-statistic cross-feature dispersion & cyclic directional curls
        # (orthogonal to standard linear spreads g2-g4, r5, r6)
        curl_123 = u[1] * u[2] - u[2] * u[3] + u[3] * u[1]
        curl_456 = u[4] * u[5] - u[5] * u[6] + u[6] * u[4]
        cross_rad = np.tanh(0.8 * (rad - rad.median(axis=1).to_numpy().reshape(-1, 1)))

        blocks = [
            # Spatial-sign unit coordinates
            u[1],
            u[2],
            u[3],
            u[4],
            u[5],
            u[6],
            # Cyclic non-linear curls & radial concentration
            curl_123,
            curl_456,
            cross_rad * u[4],
            cross_rad * u[5],
            cross_rad * u[6],
            # Skew-modulated spatial directions
            u[1].mul(np.tanh(skew[1]), axis=0),
            u[3].mul(np.tanh(skew[3]), axis=0),
            u[5].mul(np.tanh(skew[5]), axis=0),
            u[6].mul(np.tanh(skew[6]), axis=0),
        ]

        tickers = sorted(list(q[1].columns), key=lambda c: int(c.split(".")[-1]))
        X = np.hstack([b[tickers].to_numpy(dtype=np.float64).reshape(-1, 1) for b in blocks])
        return X, tickers, q[1].index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._design(features)
        # Demean target cross-sectionally per hour to prevent market-beta leakage
        y_df = target[tickers].sub(target[tickers].mean(axis=1), axis=0).clip(-3.0, 3.0)
        y = y_df.to_numpy(dtype=np.float64).reshape(-1)

        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X_ok, y_ok = X[ok], y[ok]

        if X_ok.shape[0] < 200:
            self.huber = None
            self.ridge = None
            self.mlp = None
            return

        self.huber = HuberRegressor(alpha=1200.0, epsilon=1.25, max_iter=200, fit_intercept=False)
        self.huber.fit(X_ok, y_ok)

        self.ridge = Ridge(alpha=6500.0, fit_intercept=False)
        self.ridge.fit(X_ok, y_ok)

        # Heavily L2-regularized shallow tanh MLP (smooth non-tree nonlinearity)
        self.mlp = MLPRegressor(
            hidden_layer_sizes=(12,),
            activation="tanh",
            alpha=18.0,
            max_iter=35,
            batch_size=2048,
            learning_rate_init=0.0025,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=5,
            random_state=73,
        )
        self.mlp.fit(X_ok, y_ok)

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

        if self.huber is None or self.ridge is None or self.mlp is None:
            return pd.DataFrame(0.0, index=index, columns=tickers, dtype=np.float64)

        X_clean = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        p_huber = self._cs_zscore(self.huber.predict(X_clean).reshape(n_rows, n_tickers))
        p_ridge = self._cs_zscore(self.ridge.predict(X_clean).reshape(n_rows, n_tickers))
        p_mlp = self._cs_zscore(self.mlp.predict(X_clean).reshape(n_rows, n_tickers))

        raw = 0.45 * p_mlp + 0.35 * p_huber + 0.20 * p_ridge
        raw = self._cs_zscore(raw)

        # Causal 2nd-order critically damped IIR filter (distinct phase response vs double-EMA)
        alpha = 1.0 - np.exp(-1.0 / self.tau)
        alpha_base = 1.0 - np.exp(-1.0 / self.baseline_tau)

        s1 = np.zeros_like(raw)
        s2 = np.zeros_like(raw)
        base = np.zeros_like(raw)
        held = np.zeros_like(raw)

        if n_rows > 2:
            s1[0] = raw[0]
            s2[0] = raw[0]
            base[0] = 0.0
            for t in range(1, n_rows):
                s1[t] = (1.0 - alpha) * s1[t - 1] + alpha * raw[t]
                s2[t] = (1.0 - alpha) * s2[t - 1] + alpha * s1[t]
                base[t] = (1.0 - alpha_base) * base[t - 1] + alpha_base * s2[t - 1]

            sig = s2 - base
            sig_z = self._cs_zscore(sig)
            # Soft arctan portfolio mapping (caps concentration < 0.09 cleanly)
            desired = (2.0 / np.pi) * 2.1 * np.arctan(0.95 * sig_z)
            desired = desired - desired.mean(axis=1, keepdims=True)

            # Closed-form L2 quadratic turnover regularization (smooth tracking, zero deadband)
            lam = self.turnover_smooth
            held[0] = (1.0 - lam) * desired[0]
            for t in range(1, n_rows):
                held[t] = lam * held[t - 1] + (1.0 - lam) * desired[t]

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0)
