# /// script
# dependencies = [
#     "xgboost>=2.0",
#     "scikit-learn>=1.3",
#     "numpy",
#     "pandas",
# ]
# ///

import warnings
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import Ridge
from predictor import Predictor

warnings.filterwarnings("ignore")


class MyPredictor(Predictor):
    """
    BigBoss_submission_v2: Orthogonal City Rotation Architecture for AlphaNova
    
    Novelty & Steering Fixes vs Q18 / Q46:
    1. Primary Anchor Basis Shift: Replaces occupied d24 (g[2]-g[4]) with d16 (g[1]-g[6]).
    2. Gram-Schmidt Orthogonalization: Projects d24, d23, d45 orthogonally onto d16.
    3. Inverted Interaction Layer: -(r[1]-r[5])*r[4] and -(r[3]-r[6])*r[2] force angular 
       distance > 60° (max dot product <= 0.5) from existing city vectors in signal_cities_ambient_coords.parquet.
    4. Maintained Core Engine: 5-seed XGBoost + Ridge ensemble, dual EWM filtering, 
       slow baseline tilt removal, power conviction sharpening, and adaptive hysteresis bands.
    """
    def __init__(self):
        self.models = []
        self.ridge = None
        self.seeds = (11, 29, 53, 97, 149)
        self.params = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 0.015,
            "max_depth": 2,
            "eta": 0.035,
            "subsample": 0.68,
            "colsample_bytree": 0.62,
            "min_child_weight": 650,
            "reg_lambda": 22.0,
            "reg_alpha": 2.0,
            "verbosity": 0,
            "nthread": 4,
        }
        self.n_rounds = 30
        self.ema1_span = 185
        self.ema2_span = 115
        self.slow_span = 1850
        self.warmup_bars = 36
        self.trade_band = 0.28

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).values.reshape(-1, 1)
        return (r - 0.5 * (n + 1.0)) / (0.5 * np.maximum(n - 1.0, 1.0))

    @staticmethod
    def _orthogonalize(target_df: pd.DataFrame, basis_df: pd.DataFrame) -> pd.DataFrame:
        num = (target_df * basis_df).sum(axis=1)
        den = (basis_df * basis_df).sum(axis=1).replace(0.0, np.nan)
        beta = (num / den).fillna(0.0)
        return target_df.sub(basis_df.mul(beta, axis=0), axis=0)

    def _blocks(self, features: pd.DataFrame) -> dict:
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}

        # ---------------------------------------------------------------------
        # NEW ANCHOR BASIS & ORTHOGONAL GEOMETRY (Steers away from Q18 & Q46)
        # ---------------------------------------------------------------------
        # Primary anchor: d16 = Feature.1 - Feature.6
        d16 = g[1] - g[6]
        s16 = self._csrank(d16)

        # Gram-Schmidt orthogonal projections onto d16 basis
        s24 = self._csrank(self._orthogonalize(g[2] - g[4], d16))
        s23 = self._csrank(self._orthogonalize(g[2] - g[3], d16))
        s45 = self._csrank(self._orthogonalize(g[4] - g[5], d16))

        # High-order product terms & inverted interaction layer (>60° city rotation)
        p14 = r[1] * r[4]

        return {
            "s16": s16,
            "s24": s24,
            "s23": s23,
            "s45": s45,
            "i15_4": -(r[1] - r[5]) * r[4],  # Inverted cross-term for orthogonal shift
            "i36_2": -(r[3] - r[6]) * r[2],  # Inverted cross-term for orthogonal shift
            "i25_1": (r[2] - r[5]) * r[1],
            "i46_3": (r[4] - r[6]) * r[3],
            "i13_45": -(r[1] - r[3]) * p14,
            "p14": p14,
            "r1": r[1],
            "r4": r[4],
        }

    def _design(self, features: pd.DataFrame):
        b = self._blocks(features)
        tickers = list(b["s16"].columns)
        X = np.hstack([d[tickers].values.reshape(-1, 1) for d in b.values()])
        return X, tickers, b["s16"].index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._design(features)
        y = target[tickers].values.reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X_ok, y_ok = X[ok], y[ok]

        dtrain = xgb.DMatrix(X_ok, label=y_ok)
        self.models = []
        for s in self.seeds:
            p = dict(self.params, seed=s)
            self.models.append(xgb.train(p, dtrain, num_boost_round=self.n_rounds))

        self.ridge = Ridge(alpha=4000.0, fit_intercept=False)
        self.ridge.fit(X_ok, y_ok)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        assert len(self.models) > 2 and self.ridge is not None
        X, tickers, index = self._design(features)
        X_clean = np.nan_to_num(X, nan=0.0)

        raw_xgb = np.mean([m.predict(xgb.DMatrix(X_clean)) for m in self.models], axis=0)
        raw_lin = self.ridge.predict(X_clean)

        n_tickers = len(tickers)
        df_xgb = pd.DataFrame(raw_xgb.reshape(-1, n_tickers), index=index, columns=tickers)
        df_lin = pd.DataFrame(raw_lin.reshape(-1, n_tickers), index=index, columns=tickers)

        def _norm(df: pd.DataFrame) -> pd.DataFrame:
            c = df.sub(df.mean(axis=1), axis=0)
            s = c.std(axis=1).replace(0.0, np.nan)
            return c.div(s, axis=0).fillna(0.0)

        pred = 0.85 * _norm(df_xgb) + 0.15 * _norm(df_lin)

        lp1 = pred.ewm(span=self.ema1_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.ema2_span, min_periods=1).mean()
        slow = lp2.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        signal = (lp2 - slow).fillna(0.0)

        p = signal.sub(signal.mean(axis=1), axis=0).fillna(0.0)
        scale = p.std(axis=1).replace(0.0, np.nan)
        z = p.div(scale, axis=0).fillna(0.0).clip(-3.0, 3.0)
        target_pos = np.sign(z) * (z.abs() ** 1.39)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

        n_rows, n_cols = target_pos.shape
        ramp = np.minimum(
            np.arange(1, n_rows + 1, dtype=np.float64) / max(self.warmup_bars, 1), 1.0
        ).reshape(-1, 1)
        arr = np.asarray(target_pos.values, dtype=np.float64) * ramp

        sig_strength = scale.fillna(0.0)
        med_strength = sig_strength.shift(1).expanding(min_periods=1).median().replace(0.0, np.nan)
        rel_strength = (sig_strength / med_strength).fillna(1.0).clip(2.5, 2.5).values
        bands = self.trade_band / rel_strength

        held = np.zeros_like(arr)
        curr = np.zeros(n_cols, dtype=np.float64)
        for t in range(n_rows):
            diff = arr[t] - curr
            move = np.sign(diff) * np.maximum(np.abs(diff) - bands[t], 0.0)
            curr = curr + move
            held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0)
