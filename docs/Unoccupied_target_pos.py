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
from sklearn.linear_model import HuberRegressor
from predictor import Predictor

warnings.filterwarnings("ignore")


class MyPredictor(Predictor):
    def __init__(self):
        self.models = []
        self.alphas = (15.0, 40.0, 90.0)
        self.epsilons = (1.15, 1.35, 1.60)
        self.ema1_span = 260
        self.ema2_span = 180
        self.slow_span = 2200
        self.trade_band = 0.032

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).values.reshape(-1, 1)
        return (r - 0.5 * (n + 1.0)) / (0.5 * np.maximum(n - 1.0, 1.0))

    @staticmethod
    def _cs_demean_unit(df: pd.DataFrame) -> pd.DataFrame:
        c = df.sub(df.mean(axis=1), axis=0).fillna(0.0)
        norm = np.sqrt((c * c).sum(axis=1)).replace(0.0, np.nan)
        return c.div(norm, axis=0).fillna(0.0)

    def _project_out_occupied(self, target_df: pd.DataFrame, basis_list: list[pd.DataFrame]) -> pd.DataFrame:
        """Cross-sectionally orthogonalize target_df against orthonormalized basis_list."""
        out = target_df.sub(target_df.mean(axis=1), axis=0).fillna(0.0)
        ortho_basis = []
        for b in basis_list:
            v = b.sub(b.mean(axis=1), axis=0).fillna(0.0)
            for u in ortho_basis:
                proj = (v * u).sum(axis=1)
                v = v.sub(u.mul(proj, axis=0), axis=0)
            v = self._cs_demean_unit(v)
            ortho_basis.append(v)

        for u in ortho_basis:
            coef = (out * u).sum(axis=1)
            out = out.sub(u.mul(coef, axis=0), axis=0)

        return self._cs_demean_unit(out)

    def _design(self, features: pd.DataFrame):
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}

        # Basis spanning the heavily occupied F2-F4 & F6 city cluster
        occ_basis = [
            self._csrank(g[2] - g[4]),
            r[6],
        ]

        # Candidate nonlinear cross-sectional features from residual subspace (F1, F3, F5, F2+F4)
        raw_candidates = [
            r[1] - r[3],
            r[3] - r[5],
            r[1] - r[5],
            self._csrank(g[1] + g[3] - 2.0 * g[5]),
            self._csrank(g[2] + g[4] - 2.0 * g[3]),
            r[1] * r[3],
            r[3] * r[5],
            r[1] * r[5],
            (r[1] ** 2) - (r[3] ** 2),
            (r[3] ** 2) - (r[5] ** 2),
            (r[1] ** 3) - r[1],
            (r[5] ** 3) - r[5],
        ]

        ortho_blocks = [self._project_out_occupied(c, occ_basis) for c in raw_candidates]
        tickers = list(ortho_blocks[0].columns)
        X = np.hstack([b[tickers].values.reshape(-1, 1) for b in ortho_blocks])
        return X, tickers, ortho_blocks[0].index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._design(features)
        y = target[tickers].values.reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X_ok, y_ok = X[ok], y[ok]

        self.models = []
        for alpha, eps in zip(self.alphas, self.epsilons):
            reg = HuberRegressor(
                alpha=alpha,
                epsilon=eps,
                max_iter=300,
                fit_intercept=False,
            )
            reg.fit(X_ok, y_ok)
            self.models.append(reg)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        assert len(self.models) > 2
        X, tickers, index = self._design(features)
        X_clean = np.nan_to_num(X, nan=0.0)

        raw = np.mean([m.predict(X_clean) for m in self.models], axis=0)
        pred = pd.DataFrame(raw.reshape(-1, len(tickers)), index=index, columns=tickers)

        # Causal two-stage low-pass smoothing + slow baseline tilt removal
        lp1 = pred.ewm(span=self.ema1_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.ema2_span, min_periods=1).mean()
        slow = lp2.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        signal = (lp2 - slow).fillna(0.0)

        # Constant L1-norm cross-sectional portfolio weights (eliminates volatility-induced churn)
        p = signal.sub(signal.mean(axis=1), axis=0).fillna(0.0)
        l1 = p.abs().sum(axis=1).replace(0.0, np.nan)
        target_pos = p.div(l1, axis=0).fillna(0.0)

        # Causal L1 hysteresis band calibrated to unit-L1 weights
        arr = np.asarray(target_pos.values, dtype=np.float64)
        n_rows, _ = arr.shape
        held = arr.copy()
        if n_rows > 1:
            curr = arr[0].copy()
            band = self.trade_band
            for t in range(1, n_rows):
                diff = arr[t] - curr
                move = np.sign(diff) * np.maximum(np.abs(diff) - band, 0.0)
                curr = curr + move
                held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)
        out = out.sub(out.mean(axis=1), axis=0).fillna(0.0)
        return out.astype(np.float64)
