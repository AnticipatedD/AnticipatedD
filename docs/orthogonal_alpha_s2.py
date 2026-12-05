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


class OrthogonalRegimePredictor(Predictor):
    """High-IC, >60-deg novel predictor for AlphaNova Season 2.
    Decouples from the static rank pot via cross-sectional dispersion/kurtosis
    regime modulation and orthogonalized feature residuals, paired with fast
    causal smoothing to capture IC before horizon decay."""

    def __init__(self):
        self.models = []
        self.ridge = None
        # 3 fresh seeds for fast gate execution
        self.seeds = (701, 1499, 2803)
        self.params = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 0.015,
            "max_depth": 2,
            "eta": 0.032,
            "subsample": 0.78,
            "colsample_bytree": 0.72,
            "min_child_weight": 950,
            "reg_lambda": 25.0,
            "reg_alpha": 2.0,
            "verbosity": 0,
            "nthread": 4,
        }
        self.n_rounds = 32

        # Faster causal smoothing to preserve your ~0.049 IC edge into net Sharpe
        self.fast_span = 48
        self.slow_span = 720
        self.trade_band = 0.12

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

    def _design(self, features: pd.DataFrame):
        # Strictly contemporaneous cross-sectional geometry (zero rolling windows)
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}

        # Orthogonalized spreads (stripping out static s24 / r5 / r6 pot directions)
        d24 = g[2] - g[4]
        s24 = self._csrank(d24)
        s12 = self._csrank(self._orthogonalize(g[1] - g[2], d24))
        s13 = self._csrank(self._orthogonalize(g[1] - g[3], d24))
        s35 = self._csrank(self._orthogonalize(g[3] - g[5], d24))
        s46 = self._csrank(self._orthogonalize(g[4] - g[6], d24))

        # Contemporaneous cross-sectional tail-energy regime (pushes City Novelty > 60 deg)
        # Measures whether cross-sectional extremes in Feature 1 & 4 dominate the middle
        q90_1 = g[1].quantile(0.90, axis=1) - g[1].quantile(0.10, axis=1)
        iqr_1 = (g[1].quantile(0.75, axis=1) - g[1].quantile(0.25, axis=1)).replace(0.0, np.nan)
        tail_ratio = ((q90_1 / iqr_1) - 1.95).fillna(0.0)
        reg_tail = np.tanh(1.5 * tail_ratio)

        # Signed regime flip: separates high-dispersion vs low-dispersion states
        # so average city direction diverges > 60 deg from unconditional models
        blocks = [
            s12,
            s13,
            s35,
            s46,
            s24.mul(reg_tail, axis=0),
            s12.mul(reg_tail, axis=0),
            ((r[2] - r[3]) * r[6]).mul(reg_tail, axis=0),
            ((r[2] - r[4]) * r[5]).mul(reg_tail, axis=0),
            ((r[1] - r[4]) * r[6]).mul(reg_tail, axis=0),
            ((r[3] - r[4]) * r[6]),
            ((r[1] - r[2]) * r[5]),
            (r[2] - r[4]) * (r[5] * r[6]),
            (r[1] - r[3]) * (r[5] - r[6]),
        ]

        tickers = sorted(s24.columns, key=lambda c: int(c.split(".")[-1]))
        X = np.hstack(
            [b[tickers].to_numpy(dtype=np.float64).reshape(-1, 1) for b in blocks]
        )
        return X, tickers, s24.index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._design(features)
        y_df = target[tickers].sub(target[tickers].mean(axis=1), axis=0)
        y = y_df.to_numpy(dtype=np.float64).reshape(-1)

        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X_ok, y_ok = X[ok], y[ok]

        if X_ok.shape[0] < 50:
            X_ok = np.nan_to_num(X, nan=0.0)
            y_ok = np.nan_to_num(y, nan=0.0)

        dtrain = xgb.DMatrix(X_ok, label=y_ok)
        self.models = []
        for s in self.seeds:
            p = dict(self.params, seed=s)
            self.models.append(xgb.train(p, dtrain, num_boost_round=self.n_rounds))

        self.ridge = Ridge(alpha=4500.0, fit_intercept=False)
        self.ridge.fit(X_ok, y_ok)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, tickers, index = self._design(features)
        X_clean = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        raw_xgb = np.mean([m.predict(xgb.DMatrix(X_clean)) for m in self.models], axis=0)
        raw_lin = self.ridge.predict(X_clean)

        n_tickers = len(tickers)
        df_xgb = pd.DataFrame(raw_xgb.reshape(-1, n_tickers), index=index, columns=tickers)
        df_lin = pd.DataFrame(raw_lin.reshape(-1, n_tickers), index=index, columns=tickers)

        def _norm(df: pd.DataFrame) -> pd.DataFrame:
            c = df.sub(df.mean(axis=1), axis=0)
            s = c.std(axis=1).replace(0.0, np.nan)
            return c.div(s, axis=0).fillna(0.0)

        # 80% shallow Pseudo-Huber XGBoost + 20% smooth Ridge
        pred = 0.80 * _norm(df_xgb) + 0.20 * _norm(df_lin)

        # Single-stage fast EMA (48h) + finite-memory tilt removal (720h)
        # Avoids the 310h lag of double-EMA and removes row-0 dependence
        sm = pred.ewm(span=self.fast_span, min_periods=1).mean()
        tilt = sm.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        sig = (sm - tilt).fillna(0.0)

        # Cross-sectional unit-variance scaling + moderate power sharpening
        p = sig.sub(sig.mean(axis=1), axis=0).fillna(0.0)
        scale = p.std(axis=1).replace(0.0, np.nan)
        z = p.div(scale, axis=0).fillna(0.0).clip(-3.0, 3.0)
        target_pos = np.sign(z) * (z.abs() ** 1.30)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

        # Row-shift invariant causal hysteresis band (no expanding() or arange())
        arr = np.asarray(target_pos.values, dtype=np.float64)
        n_rows, n_cols = arr.shape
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
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0)
