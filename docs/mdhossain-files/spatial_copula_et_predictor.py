import warnings
import numpy as np
import pandas as pd
from scipy.special import ndtri
from sklearn.ensemble import ExtraTreesRegressor
from predictor import Predictor

warnings.filterwarnings("ignore")


class MyPredictor(Predictor):
    def __init__(self):
        self.model = ExtraTreesRegressor(
            n_estimators=120,
            max_depth=3,
            min_samples_leaf=450,
            max_features=0.6,
            bootstrap=True,
            max_samples=0.75,
            random_state=101,
            n_jobs=4,
        )
        self.ema1_span = 180
        self.ema2_span = 120
        self.slow_span = 1800
        self.trade_band = 0.28

    @staticmethod
    def _gauss_rank(df: pd.DataFrame) -> pd.DataFrame:
        """Maps each row's cross-sectional ranks to standard normal quantiles [-2.5, 2.5]."""
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).values.reshape(-1, 1)
        u = np.clip(r / (n + 1.0), 0.01, 0.99)
        return pd.DataFrame(ndtri(u), index=df.index, columns=df.columns).fillna(0.0)

    def _design(self, features: pd.DataFrame):
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        tickers = sorted(g[1].columns, key=lambda c: int(c.split(".")[-1]))
        index = g[1].index

        # 1. Gaussian-copula marginal transforms (captures tail convexity)
        z = {i: self._gauss_rank(g[i][tickers]) for i in range(1, 7)}

        # 2. Cross-sectional regime dispersion (same-hour volatility state)
        disp = sum(g[i][tickers].std(axis=1) for i in range(1, 7)) / 6.0
        disp_norm = (
            disp / disp.ewm(span=240, min_periods=1).mean().replace(0.0, np.nan)
        ).fillna(1.0).clip(0.5, 2.0)

        # 3. Signed geometric copula concordance across distinct feature pairs
        def _concordance(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
            return np.sign(a * b) * np.sqrt((a * b).abs())

        blocks = [
            _concordance(z[1], z[4]),
            _concordance(z[2], z[5]),
            _concordance(z[3], z[6]),
            _concordance(z[1], z[3]),
            _concordance(z[4], z[6]),
            (z[1] * z[2] * z[3]).clip(-4.0, 4.0),
            (z[4] * z[5] * z[6]).clip(-4.0, 4.0),
            z[3].mul(disp_norm, axis=0),
            z[4].mul(disp_norm, axis=0),
        ]

        X = np.hstack([b.values.reshape(-1, 1) for b in blocks])
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        return X, tickers, index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._design(features)
        y = target[tickers].values.reshape(-1)
        ok = np.isfinite(y) & (np.abs(y) > 1e-12)
        if ok.sum() < 200:
            ok = np.isfinite(y)
        self.model.fit(X[ok], y[ok])

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, tickers, index = self._design(features)
        orig_cols = list(features["Feature.1"].columns)
        n_tickers = len(tickers)

        if len(index) == 0:
            return pd.DataFrame(0.0, index=index, columns=orig_cols)

        raw = self.model.predict(X).reshape(-1, n_tickers)
        pred = pd.DataFrame(raw, index=index, columns=tickers)

        # Causal 2-stage low-pass smoothing + slow baseline removal
        lp1 = pred.ewm(span=self.ema1_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.ema2_span, min_periods=1).mean()
        slow = lp2.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        signal = (lp2 - slow).fillna(0.0)

        # Cross-sectional standardization & conviction scaling
        p = signal.sub(signal.mean(axis=1), axis=0).fillna(0.0)
        scale = p.std(axis=1).replace(0.0, np.nan)
        z = p.div(scale, axis=0).fillna(0.0).clip(-3.0, 3.0)
        target_pos = np.sign(z) * (z.abs() ** 1.35)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

        # Causal hysteresis filter to control 5 bp transaction cost
        arr = np.asarray(target_pos.values, dtype=np.float64)
        n_rows = arr.shape[0]
        held = arr.copy()
        if n_rows > 2:
            curr = arr[0].copy()
            band = self.trade_band
            for t in range(1, n_rows):
                diff = arr[t] - curr
                move = np.sign(diff) * np.maximum(np.abs(diff) - band, 0.0)
                curr = curr + move
                held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)[orig_cols]
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0)
