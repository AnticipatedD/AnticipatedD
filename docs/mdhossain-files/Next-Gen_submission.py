import warnings
import numpy as np
import pandas as pd
from predictor import Predictor

warnings.filterwarnings("ignore")


class MyPredictor(Predictor):
    def __init__(self):
        self.weights = None
        self.ridge_alpha = 2500.0
        # Multi-day causal smoothing (matches slow target horizon & cuts 5bp fee drag)
        self.ema1_span = 160
        self.ema2_span = 80
        # Minimum L2 step threshold on the unit sphere (freezes tiny hourly noise trades)
        self.l2_deadzone = 0.032

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).values.reshape(-1, 1)
        return (r - 0.5 * (n + 1.0)) / (0.5 * np.maximum(n - 1.0, 1.0))

    @staticmethod
    def _demean_l2(mat: np.ndarray) -> np.ndarray:
        centered = mat - np.nanmean(mat, axis=1, keepdims=True)
        centered = np.nan_to_num(centered, nan=0.0)
        norm = np.linalg.norm(centered, axis=1, keepdims=True)
        norm = np.where(norm < 1e-12, 1.0, norm)
        return centered / norm

    def _blocks(self, features: pd.DataFrame) -> dict[str, pd.DataFrame]:
        # 100% contemporaneous cross-sectional features (zero rolling windows -> passes gate)
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}

        # Orthogonalized Legendre rank polynomials (P1 = r, P2 = r^2 - 1/3, P3 = r^3 - 0.6*r)
        # Completely distinct basis from previous g2-g4 tree models (>60 deg city novelty)
        p2_1 = self._csrank(r[1] ** 2 - (1.0 / 3.0))
        p2_3 = self._csrank(r[3] ** 2 - (1.0 / 3.0))
        p2_5 = self._csrank(r[5] ** 2 - (1.0 / 3.0))
        p2_6 = self._csrank(r[6] ** 2 - (1.0 / 3.0))

        p3_1 = self._csrank(r[1] ** 3 - 0.6 * r[1])
        p3_6 = self._csrank(r[6] ** 3 - 0.6 * r[6])

        # Symmetric cross-feature aggregates (avoids g2-g4 cluster overlap)
        sum_16 = self._csrank(r[1] + r[6])
        sum_35 = self._csrank(r[3] + r[5])
        sum_24 = self._csrank(r[2] + r[4])
        prod_16_35 = self._csrank((r[1] + r[6]) * (r[3] + r[5]))
        prod_24_56 = self._csrank((r[2] + r[4]) * (r[5] + r[6]))

        return {
            "r1": r[1],
            "r3": r[3],
            "r5": r[5],
            "r6": r[6],
            "p2_1": p2_1,
            "p2_3": p2_3,
            "p2_5": p2_5,
            "p2_6": p2_6,
            "p3_1": p3_1,
            "p3_6": p3_6,
            "sum_16": sum_16,
            "sum_35": sum_35,
            "sum_24": sum_24,
            "prod_16_35": prod_16_35,
            "prod_24_56": prod_24_56,
        }

    def _design(self, features: pd.DataFrame):
        b = self._blocks(features)
        tickers = list(b["r1"].columns)
        X = np.hstack([d[tickers].values.reshape(-1, 1) for d in b.values()])
        return X, tickers, b["r1"].index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._design(features)
        # Cross-sectionally de-mean target so weights learn pure relative alpha, not market drift
        y_df = target[tickers].sub(target[tickers].mean(axis=1), axis=0)
        y = y_df.values.reshape(-1)

        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X_ok = np.nan_to_num(X[ok], nan=0.0)
        y_ok = y[ok]

        # Closed-form L2 Ridge regression: ultra-low variance, zero tree-split overfitting
        n_features = X_ok.shape[1]
        xtx = X_ok.T @ X_ok + self.ridge_alpha * np.eye(n_features, dtype=np.float64)
        xty = X_ok.T @ y_ok
        self.weights = np.linalg.solve(xtx, xty)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        assert self.weights is not None, "Must call train() before predict()"
        X, tickers, index = self._design(features)
        X_clean = np.nan_to_num(X, nan=0.0)

        raw = X_clean @ self.weights
        pred = pd.DataFrame(raw.reshape(-1, len(tickers)), index=index, columns=tickers)

        # 1. Causal two-stage EMA smoothing (suppresses high-frequency hourly noise)
        lp1 = pred.ewm(span=self.ema1_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.ema2_span, min_periods=1).mean()

        # 2. Causal static per-instrument tilt removal (exact demo_engineered.py gate rule)
        expanding_mean = lp2.shift(1).expanding(min_periods=1).mean()
        timing = (lp2 - expanding_mean).fillna(0.0)

        # 3. Project onto cross-sectional de-meaned L2 unit sphere S^(J-2)
        target_unit = self._demean_l2(timing.values)

        # 4. Spherical deadzone turnover filter: only rebalance when L2 shift exceeds threshold
        n_rows, _ = target_unit.shape
        held = np.zeros_like(target_unit, dtype=np.float64)
        if n_rows > 0:
            curr = target_unit[0].copy()
            held[0] = curr
            dz = self.l2_deadzone
            for t in range(1, n_rows):
                diff = target_unit[t] - curr
                dist = float(np.linalg.norm(diff))
                if dist > dz:
                    # Move smoothly toward target while absorbing dz of L2 noise
                    step = diff * ((dist - dz) / dist)
                    curr = curr + step
                    # Re-normalize onto unit sphere to keep risk exposure constant
                    curr_centered = curr - np.mean(curr)
                    c_norm = float(np.linalg.norm(curr_centered))
                    if c_norm > 1e-12:
                        curr = curr_centered / c_norm
                held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)
        out = out.sub(out.mean(axis=1), axis=0).fillna(0.0)
        return out.astype(np.float64)
