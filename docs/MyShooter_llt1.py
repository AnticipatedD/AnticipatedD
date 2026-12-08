import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from predictor import Predictor

warnings.filterwarnings("ignore")


class SkewRegimeRidgePredictor(Predictor):
    def __init__(self):
        self.model = None
        self.alpha = 5050.0
        self.smooth_span = 0.08
        self.slow_span = 780
        self.trade_band = 0.29

    @staticmethod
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
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}

        # Contemporaneous cross-sectional skew regime indicator (zero rolling windows)
        skew6 = (g[6].mean(axis=1) - g[6].median(axis=1)) / g[6].std(axis=1).replace(0.0, np.nan)
        reg = np.tanh(2.5 * skew6.fillna(0.0))

        s24 = self._csrank(g[2] - g[4])
        s12 = self._csrank(self._orthogonalize(g[1] - g[2], g[2] - g[4]))
        s13 = self._csrank(self._orthogonalize(g[1] - g[3], g[2] - g[4]))

        # Regime-conditioned interactions decouple static city coordinates from unconditional ranks
        blocks = [
            s24.mul(reg, axis=0),
            s12.mul(reg, axis=0),
            s13.mul(reg, axis=0),
            ((r[2] - r[3]) * r[6]).mul(reg, axis=0),
            ((r[2] - r[4]) * r[5]).mul(reg, axis=0),
            ((r[1] - r[4]) * r[6]).mul(reg, axis=0),
            (r[5] * r[6]).mul(reg, axis=0),
            r[6].mul(reg, axis=0),
            r[5].mul(reg, axis=0),
            (r[5] ** 2) - (r[6] ** 2),
            (r[1] - r[4]) * (r[5] - r[6]),
        ]

        tickers = list(s24.columns)
        X = np.hstack(
            [b[tickers].to_numpy(dtype=np.float64).reshape(-1, 1) for b in blocks]
        )
        return X, tickers, s24.index
        
    def _design(self, features: pd.DataFrame):
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}

        sk5 = self._cs_skew(g[5])
        sk6 = self._cs_skew(g[6])
        sk1 = self._cs_skew(g[1])

        blocks = [
            r[5].mul(sk6, axis=0),
            r[6].mul(sk5, axis=0),
            (r[1] - r[4]).mul(sk6, axis=0),
            (r[2] - r[3]).mul(sk5, axis=0),
            (r[5] - r[6]).mul(sk1, axis=0),
            r[1].mul(sk5, axis=0),
            r[2].mul(sk6, axis=0),
            r[3].mul(sk5, axis=0),
            r[4].mul(sk6, axis=0),
        ]
        tickers = list(r[1].columns)
        X = np.hstack([b[tickers].to_numpy(dtype=np.float64).reshape(-1, 1) for b in blocks])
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

        sm = pred.ewm(span=self.smooth_span, min_periods=1).mean()
        tilt = sm.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        sig = (sm - tilt).fillna(0.0)

        p = sig.sub(sig.mean(axis=1), axis=0).fillna(0.0)
        std = p.std(axis=1)
        safe_std = std.where(std > 1e-12, 1.0)
        z = p.div(safe_std, axis=0).where(std > 1e-12, 0.0).clip(-3.0, 3.0)
        target_pos = z.sub(z.mean(axis=1), axis=0).fillna(0.0)

        arr = np.asarray(target_pos.values, dtype=np.float64)
        held = arr.copy()
        if len(arr) > 4:
            curr = arr[0].copy()
            band = self.trade_band
            for t in range(1, len(arr)):
                diff = arr[t] - curr
                curr = curr + np.sign(diff) * np.maximum(np.abs(diff) - band, 0.0)
                held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0)
