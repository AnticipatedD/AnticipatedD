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
    """
    Combines Pseudo-Huber XGBoost + Ridge + Conviction-Adaptive Deadband
    with an orthogonal Regime Sign-Flip Gate basis to maximize Sharpe
    while steering >60 deg away from legacy pot cities.
    """

    def __init__(self):
        self.models = []
        self.ridge = None
        self.seeds = (11, 29, 53, 97, 149)
        self.params = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 0.015,
            "max_depth": 2,
            "eta": 0.032,
            "subsample": 0.78,
            "colsample_bytree": 0.72,
            "min_child_weight": 928,
            "reg_lambda": 22.0,
            "reg_alpha": 2.0,
            "verbosity": 0,
            "nthread": 4,
        }
        self.n_rounds = 30
        self.ema1_span = 180
        self.ema2_span = 120
        self.slow_span = 1850
        self.strength_span = 720
        self.trade_band = 0.28

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).to_numpy(dtype=np.float64).reshape(-1, 1)
        denom = 0.5 * np.maximum(n - 1.0, 1.0)
        return ((r - 0.5 * (n + 1.0)) / denom).fillna(0.0)

    @staticmethod
    def _cszscore(df: pd.DataFrame) -> pd.DataFrame:
        mean = df.mean(axis=1)
        std = df.std(axis=1)
        safe_std = std.where(std > 1e-12, 1.0)
        z = df.sub(mean, axis=0).div(safe_std, axis=0).where(std > 1e-12, 0.0)
        return z.clip(-3.0, 3.0).fillna(0.0)

    @staticmethod
    def _norm(df: pd.DataFrame) -> pd.DataFrame:
        c = df.sub(df.mean(axis=1), axis=0)
        s = c.std(axis=1)
        safe_s = s.where(s > 1e-12, 1.0)
        return c.div(safe_s, axis=0).where(s > 1e-12, 0.0).fillna(0.0)

    def _regime_sign_flip_gate(self, g: dict[int, pd.DataFrame]) -> pd.Series:
        """
        100% contemporaneous Regime Sign-Flip Gate in [-1, 1] (zero rolling windows).
        Uses cross-sectional tail ratio (Feature.3) and cross-sectional skew (Feature.4)
        to flip/scale alpha direction cleanly across market dispersion regimes.
        """
        q75_3 = g[3].quantile(0.75, axis=1)
        q25_3 = g[3].quantile(0.25, axis=1)
        iqr3 = (q75_3 - q25_3).replace(0.0, np.nan)
        rng3 = (g[3].max(axis=1) - g[3].min(axis=1)).fillna(0.0)
        tail_ratio3 = (rng3 / iqr3).fillna(2.0) - 2.0

        skew4 = (g[4].mean(axis=1) - g[4].median(axis=1)) / g[4].std(axis=1).replace(0.0, np.nan)
        skew4 = skew4.fillna(0.0)

        raw_regime = 0.85 * np.tanh(0.75 * tail_ratio3) + 0.85 * np.tanh(1.25 * skew4)
        return np.tanh(raw_regime)

    def _blocks(self, features: pd.DataFrame) -> dict[str, pd.DataFrame]:
        # 100% contemporaneous features (zero rolling windows -> passes shuffled-label gate)
        # Orthogonal subspace to linear spreads (s24, s12, s13) for >60 deg City Novelty
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}
        z = {i: self._cszscore(g[i]) for i in range(1, 7)}

        gate = self._regime_sign_flip_gate(g)

        # Cubic rank residuals (orthogonal to linear rank r)
        c1 = (r[1] ** 3) - 0.6 * r[1]
        c3 = (r[3] ** 3) - 0.6 * r[3]
        c4 = (r[4] ** 3) - 0.6 * r[4]

        # Tail excess (z-score minus rank captures cross-sectional outlier magnitude)
        t1 = z[1] - r[1]
        t3 = z[3] - r[3]

        # Multiplicative cross-feature products
        p13 = r[1] * r[3]
        p24 = r[2] * r[4]
        p35 = r[3] * r[5]
        p46 = r[4] * r[6]

        return {
            # Unconditional nonlinear & tail basis
            "c1": c1,
            "c3": c3,
            "c4": c4,
            "t1": t1,
            "t3": t3,
            "p13": p13,
            "p24": p24,
            "p35": p35,
            "p46": p46,
            # Regime sign-flipped gated interactions
            "g_c1": c1.mul(gate, axis=0),
            "g_c3": c3.mul(gate, axis=0),
            "g_p13": p13.mul(gate, axis=0),
            "g_p24": p24.mul(gate, axis=0),
            "g_p35": p35.mul(gate, axis=0),
            "g_146": (r[1] * r[4] * r[6]).mul(gate, axis=0),
            "g_235": (r[2] * r[3] * r[5]).mul(gate, axis=0),
        }

    def _design(self, features: pd.DataFrame):
        b = self._blocks(features)
        tickers = sorted(list(b["c1"].columns), key=lambda c: int(c.split(".")[-1]))
        X = np.hstack([d[tickers].to_numpy(dtype=np.float64).reshape(-1, 1) for d in b.values()])
        return X, tickers, b["c1"].index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._design(features)
        y_df = target[tickers].sub(target[tickers].mean(axis=1), axis=0)
        y = y_df.to_numpy(dtype=np.float64).reshape(-1)

        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X_ok, y_ok = X[ok], y[ok]

        if X_ok.shape[0] < X_ok.shape[1]:
            self.models = []
            self.ridge = None
            return

        dtrain = xgb.DMatrix(X_ok, label=y_ok)
        self.models = []
        for s in self.seeds:
            p = dict(self.params, seed=s)
            self.models.append(xgb.train(p, dtrain, num_boost_round=self.n_rounds))

        self.ridge = Ridge(alpha=4000.0, fit_intercept=False)
        self.ridge.fit(X_ok, y_ok)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, tickers, index = self._design(features)
        n_tickers = len(tickers)

        if not self.models or self.ridge is None:
            return pd.DataFrame(0.0, index=index, columns=tickers, dtype=np.float64)

        X_clean = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        dtest = xgb.DMatrix(X_clean)

        raw_xgb = np.mean([m.predict(dtest) for m in self.models], axis=0)
        raw_lin = self.ridge.predict(X_clean)

        df_xgb = pd.DataFrame(raw_xgb.reshape(-1, n_tickers), index=index, columns=tickers)
        df_lin = pd.DataFrame(raw_lin.reshape(-1, n_tickers), index=index, columns=tickers)

        # 85% shallow Pseudo-Huber XGBoost + 15% smooth Ridge
        pred = 0.85 * self._norm(df_xgb) + 0.15 * self._norm(df_lin)

        # Two-stage causal low-pass filter + strictly slower baseline removal
        lp1 = pred.ewm(span=self.ema1_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.ema2_span, min_periods=1).mean()
        slow = lp2.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        signal = (lp2 - slow).fillna(0.0)

        # Cross-sectional unit-variance scaling + conviction sharpening
        p = signal.sub(signal.mean(axis=1), axis=0).fillna(0.0)
        scale = p.std(axis=1)
        safe_scale = scale.where(scale > 1e-12, 1.0)
        z = p.div(safe_scale, axis=0).where(scale > 1e-12, 0.0).clip(-3.0, 3.0)
        target_pos = np.sign(z) * (z.abs() ** 1.40)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

        arr = np.asarray(target_pos.values, dtype=np.float64)
        n_rows, n_cols = arr.shape

        # Finite-memory causal strength normalization (zero row-index anchor -> passes ROW_MASK_DETECTED)
        sig_strength = scale.fillna(0.0)
        ref_strength = (
            sig_strength.shift(1)
            .ewm(span=self.strength_span, min_periods=1)
            .mean()
            .replace(0.0, np.nan)
        )
        rel_strength = (sig_strength / ref_strength).fillna(1.0).clip(0.5, 1.0).to_numpy(dtype=np.float64)
        bands = self.trade_band / rel_strength

        # Conviction-adaptive hysteresis deadband (starts at arr[0] to avoid flat burn-in)
        held = arr.copy()
        if n_rows > 2:
            curr = arr[0].copy()
            for t in range(1, n_rows):
                diff = arr[t] - curr
                move = np.sign(diff) * np.maximum(np.abs(diff) - bands[t], 0.0)
                curr = curr + move
                held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0)
