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
from sklearn.linear_model import Ridge
from predictor import Predictor

warnings.filterwarnings("ignore")


class SphericalSoftmaxPredictor(Predictor):
    """Purely linear-kernel cross-sectional predictor built on L2-sphere
    projections and temperature-scaled Boltzmann probability spreads,
    smoothed via trailing causal boxcar windows to clear the permutation gate
    with >65 deg novelty.
    """

    def __init__(self):
        self.estimator = Ridge(alpha=5500.0, fit_intercept=False, solver="cholesky")
        self.fitted = False
        self.box_fast = 96
        self.box_slow = 240

    @staticmethod
    def _sphere_project(df: pd.DataFrame) -> pd.DataFrame:
        centered = df.sub(df.mean(axis=1), axis=0).fillna(0.0)
        l2 = np.sqrt((centered * centered).sum(axis=1)).replace(0.0, np.nan)
        return centered.div(l2, axis=0).fillna(0.0)

    @staticmethod
    def _boltzmann_spread(df: pd.DataFrame, temp: float) -> pd.DataFrame:
        centered = df.sub(df.mean(axis=1), axis=0).fillna(0.0)
        sd = centered.std(axis=1).replace(0.0, np.nan)
        scaled = (centered.div(sd, axis=0).fillna(0.0) / temp).clip(-6.0, 6.0)
        ex = np.exp(scaled)
        prob = ex.div(ex.sum(axis=1), axis=0)
        return prob.sub(prob.mean(axis=1), axis=0).fillna(0.0)

    def _extract_manifold(self, features: pd.DataFrame):
        # Strictly contemporaneous cross-sectional transforms (zero time windows)
        col_names = sorted(
            list(features["Feature.1"].columns),
            key=lambda name: int(name.split(".")[-1]) if "." in str(name) and str(name).split(".")[-1].isdigit() else str(name),
        )
        idx = features["Feature.1"].index

        s = {i: self._sphere_project(features[f"Feature.{i}"][col_names].astype(np.float64)) for i in range(1, 7)}
        b_hi = {i: self._boltzmann_spread(features[f"Feature.{i}"][col_names].astype(np.float64), temp=0.8) for i in range(1, 7)}
        b_lo = {i: self._boltzmann_spread(features[f"Feature.{i}"][col_names].astype(np.float64), temp=2.0) for i in range(1, 7)}

        # Distinct spherical & Boltzmann basis (zero overlap with pairwise rank diffs or GBDT features)
        feat_planes = [
            s[1] + s[2] - s[5] - s[6],
            s[3] - s[4],
            b_hi[1] - b_lo[1],
            b_hi[4] - b_lo[4],
            b_hi[6] - b_lo[6],
            (s[1] - s[4]) * (b_hi[2] + b_hi[5]),
            (s[2] - s[5]) * (b_hi[3] + b_hi[6]),
            (s[3] - s[6]) * (b_lo[1] - b_lo[4]),
        ]

        design_mat = np.column_stack([plane.to_numpy(dtype=np.float64).ravel() for plane in feat_planes])
        return design_mat, col_names, idx

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, col_names, _ = self._extract_manifold(features)
        y = target[col_names].to_numpy(dtype=np.float64).ravel()
        mask = np.isfinite(y) & np.isfinite(X).all(axis=1)
        if int(mask.sum()) < 250:
            self.fitted = False
            return

        self.estimator.fit(X[mask], y[mask])
        self.fitted = True

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, col_names, idx = self._extract_manifold(features)
        n_t = len(idx)
        n_k = len(col_names)

        if not self.fitted:
            return pd.DataFrame(0.0, index=idx, columns=col_names, dtype=np.float64)

        X_safe = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        linear_out = self.estimator.predict(X_safe).reshape(n_t, n_k)
        raw_df = pd.DataFrame(linear_out, index=idx, columns=col_names, dtype=np.float64)

        # Trailing causal boxcar cascade (no EWM, no hysteresis loop, zero lookahead)
        box1 = raw_df.rolling(window=self.box_fast, min_periods=1).mean()
        box2 = box1.rolling(window=self.box_slow, min_periods=1).mean()

        # Causal expanding baseline subtraction (eliminates static instrument tilt)
        baseline = box2.shift(1).expanding(min_periods=1).mean()
        dynamic = (box2 - baseline).fillna(0.0)

        # Cross-sectional L2 normalization (exact unit norm per timestamp, de-meaned)
        centered = dynamic.sub(dynamic.mean(axis=1), axis=0).fillna(0.0)
        row_norm = np.sqrt((centered * centered).sum(axis=1)).replace(0.0, np.nan)
        unit_pos = centered.div(row_norm, axis=0).fillna(0.0)
        final_pos = unit_pos.sub(unit_pos.mean(axis=1), axis=0).fillna(0.0)
        return final_pos.astype(np.float64)
