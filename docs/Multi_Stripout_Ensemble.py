import warnings
import numpy as np
import pandas as pd
import xgboost as xgb
from predictor import Predictor

warnings.filterwarnings("ignore")

class MyPredictor(Predictor):
    def __init__(self):
        self.models = []
        self.seeds = (411, 1877, 3307)
        self.params = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 0.025,
            "max_depth": 4,
            "eta": 0.035,
            "subsample": 0.08,
            "colsample_bytree": 0.08,
            "min_child_weight": 918,
            "reg_lambda": 22.0,
            "reg_alpha": 2.5,
            "verbosity": 0,
            "nthread": 4,
        }
        self.n_rounds = 50
        self.ema1_span = 180
        self.ema2_span = 120
        self.slow_span = 1800
        self.trade_band = 0.35

    @staticmethod
    def _demean(df: pd.DataFrame) -> pd.DataFrame:
        return df.sub(df.mean(axis=1), axis=0).fillna(0.0)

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
        f1 = features["Feature.1"]
        f2 = features["Feature.2"]
        f3 = features["Feature.3"]
        f4 = features["Feature.4"]
        f5 = features["Feature.5"]
        f6 = features["Feature.6"]

        r1 = self._csrank(f1)
        r2 = self._csrank(f2)
        r3 = self._csrank(f3)
        r4 = self._csrank(f4)
        r5 = self._csrank(f5)
        r6 = self._csrank(f6)

        p1 = np.maximum(r1, 0.0) - np.maximum(-r1, 0.0) ** 2
        p2 = np.maximum(r2, 0.0) - np.maximum(-r2, 0.0) ** 2
        p3 = np.maximum(r3, 0.0) - np.maximum(-r3, 0.0) ** 2
        p4 = np.maximum(r4, 0.0) - np.maximum(-r4, 0.0) ** 2

        d12 = f1 - f2
        d13 = f1 - f3
        s12 = self._csrank(d12)
        s13 = self._csrank(self._orthogonalize(d13, d12))
        s35 = self._csrank(self._orthogonalize(f3 - f5, d12))
        s46 = self._csrank(self._orthogonalize(f4 - f6, d12))

        blocks = [
            s12,
            s13,
            s35,
            s46,
            self._csrank(p2 - p4),
            self._csrank(p1 - p3),
            (r1 - r3) * r5,
            (r3 - r4) * r6,
            (r1 - r2) * r4,
            (r2 - r5) * r3,
            np.abs(r2 - r4) * (r1 - r3),
            np.abs(r5 - r6) * (r1 - r2),
        ]

        tickers = sorted(s12.columns, key=lambda c: int(c.split(".")[-1]))
        X = np.hstack([blk[tickers].values.reshape(-1, 1) for blk in blocks])
        return X, tickers, s12.index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._design(features)
        y_df = self._demean(target[tickers])
        y = y_df.to_numpy(dtype=np.float32).reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        if int(ok.sum()) < 500:
            X_ok = np.nan_to_num(X, nan=0.0)
            y_ok = np.nan_to_num(y, nan=0.0)
        else:
            X_ok, y_ok = X[ok], y[ok]
        dtrain = xgb.DMatrix(X_ok, label=y_ok)
        self.models = [
            xgb.train(dict(self.params, seed=s), dtrain, num_boost_round=self.n_rounds)
            for s in self.seeds
        ]

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, tickers, index = self._design(features)
        dtest = xgb.DMatrix(np.nan_to_num(X, nan=0.0))

        raw = np.mean([m.predict(dtest) for m in self.models], axis=0)
        pred = self._demean(
            pd.DataFrame(raw.reshape(-1, len(tickers)), index=index, columns=tickers)
        )

        lp1 = pred.ewm(span=self.ema1_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.ema2_span, min_periods=1).mean()
        slow = lp2.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        signal = self._demean(lp2 - slow)

        scale = signal.std(axis=1).replace(0.0, np.nan)
        z = signal.div(scale, axis=0).fillna(0.0).clip(-2.5, 2.5)
        target_pos = np.sign(z) * (z.abs() ** 1.35)
        target_pos = self._demean(target_pos)

        arr = np.asarray(target_pos.values, dtype=np.float32)
        n_rows = arr.shape[0]
        held = arr.copy()
        if n_rows > 0:
            curr = arr[0].copy()
            for t in range(1, n_rows):
                diff = arr[t] - curr
                curr = curr + np.sign(diff) * np.maximum(np.abs(diff) - self.trade_band, 0.0)
                held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float32)
        return self._demean(out)
