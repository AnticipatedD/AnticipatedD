# /// script
# dependencies = [
#   "scikit-learn>=1.4",
#   "numpy",
#   "pandas",
# ]
# ///

import warnings
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from predictor import Predictor

warnings.filterwarnings("ignore")


class RegularizedInteractionPredictor(Predictor):
    def __init__(self):
        self.ridge = None
        self.ridge_alpha = 15000.0
        self.ewm_span = 120
        self.trade_band = 0.20

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        ranks = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).to_numpy(dtype=np.float64).reshape(-1, 1)
        denom = np.maximum(n - 1.0, 1.0)
        return (ranks - 0.5 * (n + 1.0)) / denom * 2.0

    @staticmethod
    def _robust_unit(df: pd.DataFrame) -> pd.DataFrame:
        med = df.median(axis=1)
        mad = df.sub(med, axis=0).abs().median(axis=1).replace(0.0, np.nan)
        z = df.sub(med, axis=0).div(1.4826 * mad, axis=0)
        return np.tanh(0.65 * z).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    def _design(self, features: pd.DataFrame):
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        r = {i: self._csrank(g[i]).fillna(0.0) for i in range(1, 7)}
        u = {i: self._robust_unit(g[i]) for i in range(1, 7)}

        blocks = [r[i] for i in range(1, 7)]

        # Antisymmetric pairwise interactions
        pair_rank = {}
        for i, j in combinations(range(1, 7), 2):
            pair_rank[(i, j)] = r[i] - r[j]
            asym = u[i] * (u[j] ** 2) - u[j] * (u[i] ** 2)
            blocks.append(self._csrank(asym).fillna(0.0))

        # Signed geometric triples
        triples = (
            (1, 4, 6), (1, 5, 3), (2, 5, 6),
            (2, 6, 4), (3, 6, 1), (4, 5, 2),
        )
        for i, j, k in triples:
            d = pair_rank[(min(i, j), max(i, j))]
            if i > j:
                d = -d
            geom = np.sign(d) * np.sqrt(d.abs() * r[k].abs())
            blocks.append(self._csrank(geom).fillna(0.0))

        tickers = list(features["Feature.1"].columns)
        X = np.column_stack([
            b[tickers].to_numpy(dtype=np.float64).reshape(-1) for b in blocks
        ])
        return X, tickers, features["Feature.1"].index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._design(features)
        y = target[tickers].to_numpy(dtype=np.float64).reshape(-1)
        valid = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X_fit, y_fit = X[valid], y[valid]

        if X_fit.shape[0] < 100:
            raise ValueError("Insufficient finite training rows.")

        # Cross-sectionally standardize target during training for scale stability
        y_df = target[tickers]
        y_cs = y_df.sub(y_df.mean(axis=1), axis=0).div(
            y_df.std(axis=1).replace(0.0, np.nan), axis=0
        ).to_numpy(dtype=np.float64).reshape(-1)
        y_fit = np.nan_to_num(y_cs[valid], nan=0.0)

        self.ridge = Ridge(
            alpha=self.ridge_alpha,
            fit_intercept=False,
            solver="lsqr",
        )
        self.ridge.fit(X_fit, y_fit)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        if self.ridge is None:
            raise RuntimeError("Call train() before predict().")

        X, tickers, index = self._design(features)
        X_clean = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        raw = self.ridge.predict(X_clean)

        n_assets = len(tickers)
        pred = pd.DataFrame(
            raw.reshape(-1, n_assets), index=index, columns=tickers
        )

        # Single causal smoothing pass without destructive long-span subtraction
        smooth = pred.ewm(span=self.ewm_span, min_periods=1).mean()
        centered = smooth.sub(smooth.mean(axis=1), axis=0).fillna(0.0)
        dispersion = centered.std(axis=1).replace(0.0, np.nan)
        z = centered.div(dispersion, axis=0).fillna(0.0).clip(-3.0, 3.0)

        # Hysteresis turnover filter
        values = z.to_numpy(dtype=np.float64)
        n_rows, n_assets = values.shape
        held = np.empty_like(values)
        curr = values[0].copy()
        held[0] = curr
        band = self.trade_band
        for t in range(1, n_rows):
            delta = values[t] - curr
            step = np.sign(delta) * np.maximum(np.abs(delta) - band, 0.0)
            curr = curr + step
            held[t] = curr

        output = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)
        return output.sub(output.mean(axis=1), axis=0).fillna(0.0)
