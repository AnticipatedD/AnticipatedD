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
from sklearn.ensemble import HistGradientBoostingRegressor
from predictor import Predictor

warnings.filterwarnings("ignore")


class OrthogonalSubspacePredictor(Predictor):
    """Second-city cross-sectional predictor using HistGradientBoosting over
    orthogonalized higher-order feature interactions.

    Explicitly projects out primary marginal and pairwise basis directions
    cross-sectionally so predictions occupy a >60-degree distinct spherical
    neighborhood while retaining smooth causal turnover control.
    """

    def __init__(self):
        self.models = []
        self.seeds = (19, 61, 109)
        self.ema1_span = 180
        self.ema2_span = 120
        self.slow_span = 1200
        self.trade_band = 0.26

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).to_numpy(dtype=np.float64).reshape(-1, 1)
        denom = 0.5 * np.maximum(n - 1.0, 1.0)
        return ((r - 0.5 * (n + 1.0)) / denom).fillna(0.0)

    @staticmethod
    def _project_out_basis(
        target_df: pd.DataFrame, basis_list: list[pd.DataFrame]
    ) -> pd.DataFrame:
        res = target_df.sub(target_df.mean(axis=1), axis=0).fillna(0.0)
        for b in basis_list:
            b_c = b.sub(b.mean(axis=1), axis=0).fillna(0.0)
            num = (res * b_c).sum(axis=1)
            den = (b_c * b_c).sum(axis=1)
            beta = np.where(den > 1e-12, num / np.where(den > 1e-12, den, 1.0), 0.0)
            res = res.sub(b_c.mul(beta, axis=0), axis=0)
        return res

    def _design(self, features: pd.DataFrame):
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}

        # Basis capturing primary occupied subspace (marginals + 2-4 spread + 5-6 product)
        occupied_basis = [
            r[1], r[2], r[3], r[4], r[5], r[6],
            r[2] - r[4],
            r[5] * r[6],
        ]

        # Contemporaneous cross-sectional dispersion & skew regime scalars
        disp13 = (g[1] - g[3]).std(axis=1)
        reg_disp = np.tanh(((disp13 / disp13.shift(1).ewm(span=480, min_periods=1).mean().replace(0.0, np.nan)) - 1.0).fillna(0.0))

        skew3 = ((g[3].mean(axis=1) - g[3].median(axis=1)) / g[3].std(axis=1).replace(0.0, np.nan)).fillna(0.0)
        reg_skew = np.tanh(2.0 * skew3)

        # Complementary cross-sectional interactions in the orthogonal subspace
        raw_blocks = [
            (r[1] - r[3]) * r[4],
            (r[3] - r[5]) * r[1],
            (r[1] - r[6]) * r[3],
            (r[4] - r[5]) * r[2],
            (r[1] * r[3]) - (r[2] * r[4]),
            (r[1] * r[4]) - (r[3] * r[5]),
            ((r[1] - r[3]) * r[4]).mul(reg_disp, axis=0),
            ((r[3] - r[5]) * r[1]).mul(reg_skew, axis=0),
            (r[1] ** 2) - (r[3] ** 2),
            (r[4] ** 2) - (r[2] ** 2),
        ]

        blocks = [
            self._csrank(self._project_out_basis(blk, occupied_basis))
            for blk in raw_blocks
        ]

        tickers = list(r[1].columns)
        X = np.hstack(
            [b[tickers].to_numpy(dtype=np.float64).reshape(-1, 1) for b in blocks]
        )
        return X, tickers, r[1].index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._design(features)
        y = target[tickers].to_numpy(dtype=np.float64).reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X_ok, y_ok = X[ok], y[ok]

        if len(y_ok) < 500:
            raise ValueError("Insufficient finite training rows.")

        self.models = []
        for s in self.seeds:
            hgb = HistGradientBoostingRegressor(
                loss="squared_error",
                max_iter=32,
                learning_rate=0.035,
                max_leaf_nodes=4,
                max_depth=2,
                min_samples_leaf=950,
                l2_regularization=32.0,
                max_bins=64,
                random_state=s,
            )
            hgb.fit(X_ok, y_ok)
            self.models.append(hgb)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        assert len(self.models) == len(self.seeds)
        X, tickers, index = self._design(features)
        X_clean = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        raw = np.mean([m.predict(X_clean) for m in self.models], axis=0)
        pred = pd.DataFrame(raw.reshape(-1, len(tickers)), index=index, columns=tickers)

        lp1 = pred.ewm(span=self.ema1_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.ema2_span, min_periods=1).mean()
        slow = lp2.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        signal = (lp2 - slow).fillna(0.0)

        p = signal.sub(signal.mean(axis=1), axis=0).fillna(0.0)
        scale = p.std(axis=1).replace(0.0, np.nan)
        z = p.div(scale, axis=0).fillna(0.0).clip(-3.0, 3.0)
        target_pos = np.sign(z) * (z.abs() ** 1.40)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

        arr = target_pos.to_numpy(dtype=np.float64)
        n_rows, n_cols = arr.shape
        held = np.empty_like(arr)
        curr = arr[0].copy()
        held[0] = curr
        band = self.trade_band
        for t in range(1, n_rows):
            diff = arr[t] - curr
            move = np.sign(diff) * np.maximum(np.abs(diff) - band, 0.0)
            curr = curr + move
            held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0)
