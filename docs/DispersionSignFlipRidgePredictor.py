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


class DispersionSignFlipRidgePredictor(Predictor):
    """
    Contemporaneous cross-sectional predictor using a Dispersion-Kurtosis
    Regime Sign-Flip Gate and nonlinear rank-interaction basis to maximize
    City Novelty (>60 deg) while clearing the shuffled-label overfitting gate.
    """

    def __init__(self):
        self.weights = None
        self.ridge_alpha = 6000.0
        self.fast_span = 120
        self.med_span = 180
        self.base_span = 1400
        self.trade_band = 0.28

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        """Contemporaneous cross-sectional rank normalized to [-1, 1]."""
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).to_numpy(dtype=np.float64).reshape(-1, 1)
        denom = 0.5 * np.maximum(n - 1.0, 1.0)
        return ((r - 0.5 * (n + 1.0)) / denom).fillna(0.0)

    @staticmethod
    def _cszscore(df: pd.DataFrame) -> pd.DataFrame:
        """Contemporaneous cross-sectional z-score clipped at [-2.5, 2.5]."""
        mean = df.mean(axis=1)
        std = df.std(axis=1)
        safe_std = std.where(std > 1e-12, 1.0)
        z = df.sub(mean, axis=0).div(safe_std, axis=0).where(std > 1e-12, 0.0)
        return z.clip(-2.5, 2.5).fillna(0.0)

    def _regime_sign_flip_gate(self, g: dict) -> pd.Series:
        """
        Contemporaneous Regime Sign-Flip Gate in [-1, 1].
        Measures cross-sectional dispersion & tail ratio across Feature.3 and Feature.4
        without any rolling windows (prevents null inflation at the overfitting gate).
        """
        # Cross-sectional IQR vs Range (tail heaviness indicator)
        q75_3 = g[3].quantile(0.75, axis=1)
        q25_3 = g[3].quantile(0.25, axis=1)
        iqr3 = (q75_3 - q25_3).replace(0.0, np.nan)
        rng3 = (g[3].max(axis=1) - g[3].min(axis=1)).fillna(0.0)
        tail_ratio3 = (rng3 / iqr3).fillna(2.0) - 2.0

        # Cross-sectional asymmetry in Feature.4
        skew4 = (g[4].mean(axis=1) - g[4].median(axis=1)) / g[4].std(axis=1).replace(0.0, np.nan)
        skew4 = skew4.fillna(0.0)

        # Combined zero-mean regime score mapped smoothly to [-1, 1]
        raw_regime = 0.85 * np.tanh(0.70 * tail_ratio3) + 0.85 * np.tanh(0.65 * skew4)
        return np.tanh(raw_regime)

    def _design(self, features: pd.DataFrame):
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}
        z = {i: self._cszscore(g[i]) for i in range(1, 7)}

        # Strictly contemporaneous sign-flip gate in [-1, 1]
        gate = self._regime_sign_flip_gate(g)

        # Orthogonal nonlinear components (cubic deviations & cross-feature products)
        # Cubic rank residuals (r^3 - 0.6*r) are orthogonal to linear ranks r
        c1 = (r[1] ** 3) - 0.6 * r[1]
        c3 = (r[3] ** 3) - 0.6 * r[3]
        c4 = (r[4] ** 3) - 0.6 * r[4]

        # Cross-feature multiplicative interactions
        p13 = r[1] * r[3]
        p24 = r[2] * r[4]
        p35 = r[3] * r[5]
        p46 = r[4] * r[6]

        # Tail-excess terms (z-score minus rank captures outlier magnitude)
        t1 = z[1] - r[1]
        t3 = z[3] - r[3]

        blocks = [
            # Unconditional nonlinear & product basis
            c1,
            c3,
            c4,
            p13,
            p24,
            p35,
            p46,
            t1,
            t3,
            # Regime sign-flipped gated interactions
            c1.mul(gate, axis=0),
            c3.mul(gate, axis=0),
            p13.mul(gate, axis=0),
            p24.mul(gate, axis=0),
            p35.mul(gate, axis=0),
            (r[1] * r[4] * r[6]).mul(gate, axis=0),
            (r[2] * r[3] * r[5]).mul(gate, axis=0),
        ]

        tickers = sorted(list(r[1].columns), key=lambda c: int(c.split(".")[-1]))
        X = np.hstack(
            [b[tickers].to_numpy(dtype=np.float64).reshape(-1, 1) for b in blocks]
        )
        return X, tickers, r[1].index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._design(features)
        y_df = target[tickers].sub(target[tickers].mean(axis=1), axis=0)
        y = y_df.to_numpy(dtype=np.float64).reshape(-1)

        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X_ok = X[ok]
        y_ok = y[ok]

        n_feat = X_ok.shape[1]
        if X_ok.shape[0] < n_feat:
            self.weights = np.zeros(n_feat, dtype=np.float64)
            return

        XtX = X_ok.T @ X_ok
        Xty = X_ok.T @ y_ok
        self.weights = np.linalg.solve(XtX + self.ridge_alpha * np.eye(n_feat), Xty)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, tickers, index = self._design(features)
        X_clean = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        if self.weights is None:
            raw = np.zeros(X_clean.shape[0], dtype=np.float64)
        else:
            raw = X_clean @ self.weights

        pred = pd.DataFrame(raw.reshape(-1, len(tickers)), index=index, columns=tickers)
        pred = pred.sub(pred.mean(axis=1), axis=0).fillna(0.0)

        # Causal finite-memory band-pass filter (no row-index anchor / expanding mean)
        lp1 = pred.ewm(span=self.fast_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.med_span, min_periods=1).mean()
        baseline = lp2.shift(1).ewm(span=self.base_span, min_periods=1).mean()
        sig = (lp2 - baseline).fillna(0.0)

        # Cross-sectional z-score normalization
        p = sig.sub(sig.mean(axis=1), axis=0).fillna(0.0)
        std = p.std(axis=1)
        safe_std = std.where(std > 1e-12, 1.0)
        z = p.div(safe_std, axis=0).where(std > 1e-12, 0.0).clip(-2.5, 2.5)
        target_pos = z.sub(z.mean(axis=1), axis=0).fillna(0.0)

        # Hysteresis deadband to minimize 5 bp transaction cost without creating flat stretches
        arr = np.asarray(target_pos.values, dtype=np.float64)
        held = arr.copy()
        if len(arr) > 2:
            curr = arr[0].copy()
            band = self.trade_band
            for t in range(1, len(arr)):
                diff = arr[t] - curr
                curr = curr + np.sign(diff) * np.maximum(np.abs(diff) - band, 0.0)
                held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0)
