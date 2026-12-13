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


class SkewKurtosisRegimePredictor(Predictor):
    """Cross-sectional Skewness & Tail-Kurtosis Regime Ridge Predictor.

    Upgrades DVane_new_model (50.28 deg novelty, 0.0139 IC) to:
      1. Push City Novelty > 60 deg by centering regime multipliers and projecting
         out residual marginal rank directions.
      2. Convert 0.014+ IC into positive net Sharpe by replacing double-EWM lag
         with a single causal EWM (span=115), bounded tilt removal (span=720),
         and super-linear conviction weighting (|z|^1.35) with hysteresis.
    """

    def __init__(self):
        self.model = None
        self.alpha = 4200.0
        self.ema_span = 115
        self.slow_span = 720
        self.trade_band = 0.24
        self.power = 1.35

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).to_numpy(dtype=np.float64).reshape(-1, 1)
        denom = 0.5 * np.maximum(n - 1.0, 1.0)
        return ((r - 0.5 * (n + 1.0)) / denom).fillna(0.0)

    @staticmethod
    def _cs_skew(df: pd.DataFrame) -> pd.Series:
        med = df.median(axis=1)
        mad = df.sub(med, axis=0).abs().median(axis=1).replace(0.0, np.nan)
        raw_skew = ((df.mean(axis=1) - med) / (1.4826 * mad)).fillna(0.0)
        s = np.tanh(2.2 * raw_skew)
        # Subtract causal mean so regime multiplier has ~0 time-average (prevents marginal city drift)
        return (s - s.shift(1).ewm(span=480, min_periods=1).mean()).fillna(0.0)

    @staticmethod
    def _cs_tail_regime(df: pd.DataFrame) -> pd.Series:
        med = df.median(axis=1)
        abs_dev = df.sub(med, axis=0).abs()
        mad = abs_dev.median(axis=1).replace(0.0, np.nan)
        q90 = abs_dev.quantile(0.90, axis=1)
        tail_ratio = ((q90 / (1.4826 * mad)) - 1.645).fillna(0.0)
        t = np.tanh(1.5 * tail_ratio)
        return (t - t.shift(1).ewm(span=480, min_periods=1).mean()).fillna(0.0)

    @staticmethod
    def _project_out(target_df: pd.DataFrame, basis_list: list[pd.DataFrame]) -> pd.DataFrame:
        res = target_df.copy()
        for b in basis_list:
            num = (res * b).sum(axis=1)
            den = (b * b).sum(axis=1).replace(0.0, np.nan)
            beta = (num / den).fillna(0.0)
            res = res.sub(b.mul(beta, axis=0), axis=0)
        return res

    def _design(self, features: pd.DataFrame):
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}
        marginal_basis = [r[i] for i in range(1, 7)]

        sk1 = self._cs_skew(g[1])
        sk5 = self._cs_skew(g[5])
        sk6 = self._cs_skew(g[6])

        kt2 = self._cs_tail_regime(g[2])
        kt4 = self._cs_tail_regime(g[4])

        raw_blocks = [
            r[5].mul(sk6, axis=0),
            r[6].mul(sk5, axis=0),
            (r[1] - r[4]).mul(sk6, axis=0),
            (r[2] - r[3]).mul(sk5, axis=0),
            (r[5] - r[6]).mul(sk1, axis=0),
            (r[1] - r[3]).mul(kt4, axis=0),
            (r[4] - r[6]).mul(kt2, axis=0),
            (r[1] ** 2) - (r[3] ** 2),
            (r[5] ** 2) - (r[6] ** 2),
            (r[2] ** 3) - (r[4] ** 3),
        ]

        # Strip linear marginal projection from every block to push city >60 deg
        blocks = [
            self._csrank(self._project_out(b, marginal_basis))
            for b in raw_blocks
        ]

        tickers = list(r[1].columns)
        X = np.hstack(
            [b[tickers].to_numpy(dtype=np.float64).reshape(-1, 1) for b in blocks]
        )
        return X, tickers, r[1].index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._design(features)
        y = self._csrank(target[tickers]).to_numpy(dtype=np.float64).reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        if np.sum(ok) < 500:
            self.model = None
            return
        self.model = Ridge(alpha=self.alpha, fit_intercept=False)
        self.model.fit(X[ok], y[ok])

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, tickers, index = self._design(features)
        if self.model is None:
            return pd.DataFrame(0.0, index=index, columns=tickers, dtype=np.float64)

        raw = self.model.predict(np.nan_to_num(X, nan=0.0))
        pred = pd.DataFrame(raw.reshape(-1, len(tickers)), index=index, columns=tickers)
        pred = pred.sub(pred.mean(axis=1), axis=0).fillna(0.0)

        # Single fast EWM (avoids double-EWM phase lag) + bounded causal tilt subtraction
        smooth = pred.ewm(span=self.ema_span, min_periods=1).mean()
        tilt = smooth.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        sig = (smooth - tilt).fillna(0.0)

        p = sig.sub(sig.mean(axis=1), axis=0).fillna(0.0)
        std = p.std(axis=1)
        safe_std = std.where(std > 1e-12, 1.0)
        z = p.div(safe_std, axis=0).where(std > 1e-12, 0.0).clip(-3.0, 3.0)

        # Super-linear conviction shaping concentrates weight on strongest tails
        target_pos = np.sign(z) * (z.abs() ** self.power)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

        arr = np.asarray(target_pos.values, dtype=np.float64)
        held = arr.copy()
        if len(arr) > 1:
            curr = arr[0].copy()
            band = self.trade_band
            for t in range(1, len(arr)):
                diff = arr[t] - curr
                curr = curr + np.sign(diff) * np.maximum(np.abs(diff) - band, 0.0)
                held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0)
