# /// script
# dependencies = [
#   "scikit-learn>=1.4",
#   "numpy",
#   "pandas",
# ]
# ///

import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from predictor import Predictor

warnings.filterwarnings("ignore")


class SpectralKernelRidgePredictor(Predictor):
    """Non-tree spectral & antisymmetric cross-sectional kernel Ridge model.

    Distinct from GBDT/tanh-ratio/EWM architectures:
      - Uses L2-regularized Ridge regression on cross-sectional antisymmetric
        pairwise dominance operators, rank-cosine harmonics, and Random Fourier
        Features (RFF).
      - Deflates the crowded GBDT rank subspace so predictions occupy novel
        cities while preserving target alignment.
      - Uses bounded causal linear-trend filtering and dispersion-aware
        quadratic-cost shrinkage for 5bp turnover control.
    """

    def __init__(self, subspace_mode: int = 0, ridge_alpha: float = 1800.0):
        self.subspace_mode = subspace_mode
        self.ridge_alpha = ridge_alpha
        self.model = None
        self.feat_mean = None
        self.feat_std = None
        self.rff_W = None
        self.rff_b = None
        self.win_short = 36
        self.win_long = 288
        self.tilt_win = 480

    @staticmethod
    def _demean(df: pd.DataFrame) -> pd.DataFrame:
        return df.sub(df.mean(axis=1), axis=0).fillna(0.0)

    @staticmethod
    def _cs_gauss(df: pd.DataFrame) -> pd.DataFrame:
        """Inverse-normal (Van der Waerden) cross-sectional scores via rank."""
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).values.reshape(-1, 1)
        u = ((r - 0.5) / np.maximum(n, 1.0)).clip(0.02, 0.98)
        # Rational approximation to inverse normal CDF (Beasley-Springer-Moro)
        x = u - 0.5
        x2 = x * x
        num = x * (2.50662823884 - 18.61500062529 * x2 + 41.39119773534 * (x2 ** 2))
        den = 1.0 - 8.47351093090 * x2 + 23.08336743743 * (x2 ** 2) - 21.06224101826 * (x2 ** 3)
        z = (num / den).clip(-2.5, 2.5)
        return z.fillna(0.0)

    @classmethod
    def _deflate(cls, target_df: pd.DataFrame, basis_df: pd.DataFrame) -> pd.DataFrame:
        t_dm = cls._demean(target_df)
        b_dm = cls._demean(basis_df)
        valid = target_df.notna() & basis_df.notna()
        b_m = b_dm.where(valid, 0.0)
        num = (t_dm.where(valid, 0.0) * b_m).sum(axis=1)
        den = (b_m * b_m).sum(axis=1).replace(0.0, np.nan)
        beta = (num / den).fillna(0.0)
        return cls._demean(t_dm.sub(b_dm.mul(beta, axis=0), axis=0))

    def _init_rff(self, n_in: int, n_comp: int = 32):
        rng = np.random.default_rng(1009 + 97 * self.subspace_mode)
        self.rff_W = rng.normal(0.0, 0.45, size=(n_in, n_comp))
        self.rff_b = rng.uniform(0.0, 2.0 * np.pi, size=(1, n_comp))

    def _build_features(self, features: pd.DataFrame):
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        tickers = sorted(g[1].columns, key=lambda c: int(c.split(".")[-1]))
        z = {i: self._cs_gauss(g[i][tickers]) for i in range(1, 7)}

        # Crowded GBDT basis to optionally deflate for city diversity
        crowded_basis = self._demean(
            (z[2] - z[4]) + 0.7 * (z[1] - z[2]) + 0.6 * z[5] + 0.6 * z[6]
        )

        # 1. Harmonic Chebyshev & Cosine cross-sectional basis
        harmonics = []
        for i in range(1, 7):
            harmonics.append(np.cos(np.pi * 0.5 * z[i]))
            harmonics.append(np.sin(np.pi * 0.5 * z[i]))
            harmonics.append(z[i] ** 3 - 3.0 * z[i])  # 3rd Hermite polynomial

        # 2. Cross-sectional antisymmetric skew-operators:
        #    Measures net signed dominance of asset j over the market cross-section
        #    between feature pair (a, b): mean_k(z_a[j]*z_b[k] - z_b[j]*z_a[k])
        #    Simplifies algebraically to z_a[j]*mean(z_b) - z_b[j]*mean(z_a) on raw features,
        #    or nonlinearly via tanh-kernelized cross-sectional expectations:
        skew_pairs = [(1, 2), (1, 3), (2, 4), (3, 5), (4, 6), (5, 6), (2, 6), (1, 5)]
        skew_feats = []
        for a, b in skew_pairs:
            ta = np.tanh(z[a])
            tb = np.tanh(z[b])
            ma = ta.mean(axis=1).values.reshape(-1, 1)
            mb = tb.mean(axis=1).values.reshape(-1, 1)
            skew_op = self._demean(ta.mul(mb) - tb.mul(ma))
            skew_feats.append(skew_op)

        # 3. Cross-sectional dispersion-modulated interactions (improves IC dispersion corr)
        cs_disp = sum(g[i][tickers].std(axis=1).fillna(0.0) for i in range(1, 7)) / 6.0
        disp_norm = (cs_disp / cs_disp.rolling(240, min_periods=1).mean().replace(0.0, np.nan)).fillna(1.0).clip(0.5, 2.0)
        disp_col = disp_norm.values.reshape(-1, 1)

        disp_interactions = [
            self._demean((z[3] - z[1]).mul(disp_col)),
            self._demean((z[5] - z[6]).mul(disp_col)),
            self._demean((z[2] * z[5] - z[4] * z[6]).mul(disp_col)),
        ]

        # Rotate feature subset by subspace_mode to generate distinct orthogonal cities
        all_blocks = harmonics + skew_feats + disp_interactions
        if self.subspace_mode > 0:
            all_blocks = [self._deflate(b, crowded_basis) for b in all_blocks]
            # Drop a deterministic subset of blocks per mode so each mode spans a distinct subspace
            keep_mask = [(idx + self.subspace_mode) % 3 != 0 for idx in range(len(all_blocks))]
            all_blocks = [b for b, keep in zip(all_blocks, keep_mask) if keep]

        X_lin = np.hstack([self._demean(b).values.reshape(-1, 1) for b in all_blocks])
        X_lin = np.nan_to_num(X_lin, nan=0.0, posinf=0.0, neginf=0.0)

        if self.rff_W is None:
            self._init_rff(X_lin.shape[1], n_comp=36)

        # Random Fourier Features (RBF kernel approximation)
        proj = X_lin @ self.rff_W + self.rff_b
        X_rff = np.sqrt(2.0 / self.rff_W.shape[1]) * np.cos(proj)

        X_full = np.hstack([X_lin, X_rff])
        return X_full, tickers, g[1].index, disp_norm

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _, _ = self._build_features(features)
        y = target[tickers].values.reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X_ok, y_ok = X[ok], y[ok]

        self.feat_mean = X_ok.mean(axis=0, keepdims=True)
        self.feat_std = np.where(X_ok.std(axis=0, keepdims=True) < 1e-8, 1.0, X_ok.std(axis=0, keepdims=True))
        X_norm = (X_ok - self.feat_mean) / self.feat_std

        self.model = Ridge(alpha=self.ridge_alpha, fit_intercept=False, solver="lsqr", tol=1e-4)
        self.model.fit(X_norm, y_ok)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        assert self.model is not None, "Call train() before predict()"
        X, tickers, index, disp_norm = self._build_features(features)
        orig_cols = list(features["Feature.1"].columns)
        n_tickers = len(tickers)

        if len(index) == 0:
            return pd.DataFrame(0.0, index=index, columns=orig_cols)

        X_norm = (X - self.feat_mean) / self.feat_std
        raw = self.model.predict(X_norm)
        pred = pd.DataFrame(raw.reshape(-1, n_tickers), index=index, columns=tickers)
        pred = self._demean(pred)

        # Zero-lag causal Holt linear trend projection (replaces double-EWM phase delay)
        fast_ma = pred.rolling(window=self.win_short, min_periods=1).mean()
        slow_ma = pred.rolling(window=self.win_long, min_periods=1).mean()
        # Extrapolate local slope slightly forward to cancel MA lag without looking ahead
        de_lagged = 1.35 * fast_ma - 0.35 * slow_ma

        # Bounded causal removal of static per-ticker tilt (gate hardening)
        tilt = de_lagged.shift(1).rolling(window=self.tilt_win, min_periods=1).mean()
        signal = self._demean((de_lagged - tilt).fillna(0.0))

        # Cross-sectional normalization + dispersion-aware conviction scaling
        scale = signal.std(axis=1).replace(0.0, np.nan)
        z = signal.div(scale, axis=0).fillna(0.0).clip(-2.5, 2.5)
        disp_weight = disp_norm.values.reshape(-1, 1) ** 0.5
        pos = self._demean(z * disp_weight)

        # Bounded L2-smooth turnover filter (avoids step-jump turnover of hard trade bands)
        out = pos.rolling(window=16, min_periods=1).mean()[orig_cols].astype(np.float64)
        return self._demean(out)

predictor = SpectralKernelRidgePredictor(subspace_mode=1, ridge_alpha=1800.0)
