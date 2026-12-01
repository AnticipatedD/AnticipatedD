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
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from predictor import Predictor

warnings.filterwarnings("ignore")


class MyPredictor(Predictor):
    def __init__(self):
        self.et_models = []
        self.ridge_model = Ridge(alpha=2200.0, fit_intercept=False)
        self.seeds = (17, 53, 97, 149)

        # Low-capacity ExtraTrees (clears permutation gate while differing from XGBoost splits)
        self.et_params = {
            "n_estimators": 80,
            "max_depth": 3,
            "min_samples_leaf": 950,
            "max_features": 0.55,
            "bootstrap": True,
            "max_samples": 0.70,
            "n_jobs": 4,
        }

        # Proven multi-day filter & convex conviction scaling (1.40)
        self.ema1_span = 185
        self.ema2_span = 125
        self.slow_span = 1850
        self.trade_band = 0.28
        self.is_fitted = False

    @staticmethod
    def _cs_rank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).values.reshape(-1, 1)
        return ((r - 0.5 * (n + 1.0)) / (0.5 * np.maximum(n - 1.0, 1.0))).fillna(0.0)

    @staticmethod
    def _robust_tanh(df: pd.DataFrame, scale: float = 0.67) -> pd.DataFrame:
        med = df.median(axis=1)
        mad = (df.sub(med, axis=0)).abs().median(axis=1).replace(0.0, np.nan)
        z = df.sub(med, axis=0).div(1.4826 * mad, axis=0).fillna(0.0)
        return np.tanh(scale * z)

    @staticmethod
    def _orthogonalize_subspace(target_df: pd.DataFrame, bases: list[pd.DataFrame]) -> pd.DataFrame:
        res = target_df.copy()
        for b in bases:
            num = (res * b).sum(axis=1)
            den = (b * b).sum(axis=1).replace(0.0, np.nan)
            beta = (num / den).fillna(0.0)
            res = res.sub(b.mul(beta, axis=0), axis=0)
        return res

    def _design(self, features: pd.DataFrame):
        # 100% CONTEMPORANEOUS features ONLY (zero rolling windows -> clears permutation gate)
        g1 = features["Feature.1"]
        g2 = features["Feature.2"]
        g3 = features["Feature.3"]
        g4 = features["Feature.4"]
        g5 = features["Feature.5"]
        g6 = features["Feature.6"]

        t1 = self._robust_tanh(g1)
        t2 = self._robust_tanh(g2)
        t3 = self._robust_tanh(g3)
        t4 = self._robust_tanh(g4)
        t5 = self._robust_tanh(g5)
        t6 = self._robust_tanh(g6)

        r1 = self._cs_rank(g1)
        r2 = self._cs_rank(g2)
        r3 = self._cs_rank(g3)
        r4 = self._cs_rank(g4)
        r5 = self._cs_rank(g5)
        r6 = self._cs_rank(g6)

        # Orthogonalize ONLY against the two crowded XGBoost tree cities (t2-t4 and t3-t5)
        crowded_cities = [t2 - t4, t3 - t5]

        disp = (t1.abs() + t2.abs() + t3.abs() + t4.abs()) / 4.0

        raw_blocks = [
            # Orthogonalized primary directions in F1, F5, F6
            self._orthogonalize_subspace(t6 - t5, crowded_cities),
            self._orthogonalize_subspace(t5 + t6 - 2.0 * t1, crowded_cities),
            self._orthogonalize_subspace((t6 - t1) / (0.45 + disp), crowded_cities),
            # Nonlinear cross-feature regime interactions
            t5 * t6 - t1 * t2,
            t1 * t6 - t3 * t4,
            np.sign(t6 - t5) * np.sqrt((t6 - t5).abs() * r1.abs()),
            np.sign(t1 - t3) * np.sqrt((t1 - t3).abs() * r6.abs()),
            # Legendre rank curvature terms (P2 = r^2 - 1/3, P3 = r^3 - 0.6*r)
            r5 ** 2 - (1.0 / 3.0),
            r6 ** 2 - (1.0 / 3.0),
            r5 ** 3 - 0.6 * r5,
            r6 ** 3 - 0.6 * r6,
            (r1 + r5) * (r2 + r6),
        ]

        blocks = [self._cs_rank(blk) for blk in raw_blocks]
        tickers = list(blocks[0].columns)
        X = np.hstack([b[tickers].values.reshape(-1, 1) for b in blocks])
        return X, tickers, blocks[0].index, crowded_cities

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _, _ = self._design(features)
        aligned_target = target.reindex(index=features.index, columns=tickers)

        y_cs = aligned_target.sub(aligned_target.mean(axis=1), axis=0)
        y_std = y_cs.std(axis=1).replace(0.0, np.nan)
        y_norm = y_cs.div(y_std, axis=0).clip(-3.0, 3.0)

        y = y_norm.values.reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X_ok, y_ok = X[ok], y[ok]

        self.et_models = []
        self.is_fitted = False
        if len(y_ok) < 500:
            return

        for s in self.seeds:
            et = ExtraTreesRegressor(**dict(self.et_params, random_state=s))
            et.fit(X_ok, y_ok)
            self.et_models.append(et)

        self.ridge_model.fit(X_ok, y_ok)
        self.is_fitted = True

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, tickers, index, crowded_cities = self._design(features)
        n_rows, n_tickers = len(index), len(tickers)

        if not self.is_fitted or n_rows == 0 or n_tickers == 0:
            return pd.DataFrame(0.0, index=index, columns=tickers, dtype=np.float64)

        X_clean = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        raw_et = np.mean([m.predict(X_clean) for m in self.et_models], axis=0)
        raw_rd = self.ridge_model.predict(X_clean)

        raw = 0.55 * raw_et + 0.45 * raw_rd
        pred = pd.DataFrame(raw.reshape(n_rows, n_tickers), index=index, columns=tickers)

        # Two-stage causal low-pass filter + strictly lagged slow baseline removal
        lp1 = pred.ewm(span=self.ema1_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.ema2_span, min_periods=1).mean()
        slow = lp2.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        signal = (lp2 - slow).fillna(0.0)

        # Project residual away from old t2-t4 / t3-t5 cities so novelty stays > 60 deg
        signal = self._orthogonalize_subspace(signal, crowded_cities).fillna(0.0)

        # Proven cross-sectional unit-variance scaling + convex conviction exponent (1.40)
        p = signal.sub(signal.mean(axis=1), axis=0).fillna(0.0)
        scale = p.std(axis=1).replace(0.0, np.nan)
        z = p.div(scale, axis=0).fillna(0.0).clip(-3.0, 3.0)
        target_pos = np.sign(z) * (z.abs() ** 1.40)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

        # Clean causal hysteresis no-trade band (fixes single-ticker drift spike bug)
        arr = np.asarray(target_pos.values, dtype=np.float64)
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
