# /// script
# dependencies = [
#   "xgboost>=2.0",
#   "scikit-learn>=1.3",
#   "numpy",
#   "pandas",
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
    def __init__(self):
        self.models = []
        self.ridge = None
        self.seeds = (11, 29, 53, 97, 149)
        self.params = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 0.015,
            "max_depth": 2,
            "eta": 0.035,
            "subsample": 0.58,
            "colsample_bytree": 0.42,
            "min_child_weight": 750,
            "reg_lambda": 22.0,
            "reg_alpha": 2.0,
            "verbosity": 0,
            "nthread": 4,
        }
        self.n_rounds = 30
        self.ema1_span = 185
        self.ema2_span = 125
        self.slow_span = 1850
        self.warmup_bars = 36
        self.trade_band = 0.28

class RegimeModulatedRidgePredictor(Predictor):
    def __init__(self):
        self.weights = None
        self.ridge_alpha = 6000.0
        self.smooth_span = 90
        self.slow_span = 840
        self.trade_band = 0.29

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).to_numpy(dtype=np.float64).reshape(-1, 1)
        denom = 0.5 * np.maximum(n - 1.0, 1.0)
        return ((r - 0.5 * (n + 1.0)) / denom).fillna(0.0)

    @staticmethod
    def _orthogonalize(target_df: pd.DataFrame, basis_df: pd.DataFrame) -> pd.DataFrame:
        t_c = target_df.sub(target_df.mean(axis=1), axis=0).fillna(0.0)
        b_c = basis_df.sub(basis_df.mean(axis=1), axis=0).fillna(0.0)
        num = (t_c * b_c).sum(axis=1)
        den = (b_c * b_c).sum(axis=1)
        beta = np.where(den > 1e-12, num / np.where(den > 1e-12, den, 1.0), 0.0)
        return t_c.sub(b_c.mul(beta, axis=0), axis=0)
        
    @staticmethod
    def _orthogonalize_additional(target_df: pd.DataFrame, basis_df: pd.DataFrame) -> pd.DataFrame:
        num = (target_df * basis_df).sum(axis=1)
        den = (basis_df * basis_df).sum(axis=1).replace(0.0, np.nan)
        beta = (num / den).fillna(0.0)
        return target_df.sub(basis_df.mul(beta, axis=0), axis=0)

    def _blocks(self, features: pd.DataFrame) -> dict[str, pd.DataFrame]:
        pure cross-sectional rank geometry
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}

        d24 = g[2] - g[4]
        s24 = self._csrank(d24)
        s12 = self._csrank(self._orthogonalize(g[1] - g[2], d24))
        s13 = self._csrank(self._orthogonalize(g[1] - g[3], d24))
        s35 = self._csrank(self._orthogonalize(g[3] - g[5], d24))

        p56 = r[5] * r[6]

        return {
            "s24": s24,
            "s12": s12,
            "s13": s13,
            "s35": s35,
            "i23_6": (r[2] - r[3]) * r[6],
            "i24_5": (r[2] - r[4]) * r[5],
            "i14_6": (r[1] - r[4]) * r[6],
            "i34_6": (r[3] - r[4]) * r[6],
            "i12_5": (r[1] - r[2]) * r[5],
            "i24_56": (r[2] - r[4]) * p56,
            "p56": p56,
            "r5": r[5],
            "r6": r[6],
        }

    def _design(self, features: pd.DataFrame):
        b = self._blocks(features)
        tickers = list(b["s24"].columns)
        X = np.hstack([d[tickers].values.reshape(-1, 1) for d in b.values()])
        return X, tickers, b["s24"].index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._design(features)
        y = target[tickers].values.reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X_ok, y_ok = X[ok], y[ok]

        dtrain = xgb.DMatrix(X_ok, label=y_ok)
        self.models = []
        for s in self.seeds:
            p = dict(self.params, seed=s)
            self.models.append(
                xgb.train(p, dtrain, num_boost_round=self.n_rounds)
            )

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

        # 85% Q20-style shallow XGBoost + 15% smooth Ridge to cut tree-step churn
        pred = 0.85 * _norm(df_xgb) + 0.15 * _norm(df_lin)

        # Two-stage causal low-pass filter + slow baseline removal
        lp1 = pred.ewm(span=self.ema1_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.ema2_span, min_periods=1).mean()
        slow = lp2.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        signal = (lp2 - slow).fillna(0.0)

        # Cross-sectional unit-variance scaling + moderate conviction sharpening
        p = signal.sub(signal.mean(axis=1), axis=0).fillna(0.0)
        scale = p.std(axis=1).replace(0.0, np.nan)
        z = p.div(scale, axis=0).fillna(0.0).clip(-3.0, 3.0)
        target_pos = np.sign(z) * (z.abs() ** 1.38)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

        n_rows, n_cols = target_pos.shape
        ramp = np.minimum(
            np.arange(1, n_rows + 1, dtype=np.float64) / max(self.warmup_bars, 1), 1.0
        ).reshape(-1, 1)
        arr = np.asarray(target_pos.values, dtype=np.float64) * ramp

        # Conviction-adaptive hysteresis band: tighter when cross-sectional signal
        # dispersion is strong, wider when signal is flat to avoid 5 bp fee bleed
        sig_strength = scale.fillna(0.0)
        med_strength = sig_strength.shift(1).expanding(min_periods=1).median().replace(0.0, np.nan)
        rel_strength = (sig_strength / med_strength).fillna(1.0).clip(0.75, 1.30).values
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
