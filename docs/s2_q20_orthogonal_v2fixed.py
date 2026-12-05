import warnings
import numpy as np
import pandas as pd
import xgboost as xgb
from predictor import Predictor

warnings.filterwarnings("ignore")


class MyPredictor(Predictor):
    def __init__(self):
        self.models = []
        self.seeds = (419, 1063, 2137)
        self.params = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 0.015,
            "max_depth": 4,
            "eta": 0.05,
            "subsample": 0.08,
            "colsample_bytree": 0.08,
            "min_child_weight": 928,
            "reg_lambda": 22.0,
            "reg_alpha": 3.5,
            "verbosity": 0,
            "nthread": 4,
        }
        self.n_rounds = 50
        self.ema1_span = 180
        self.ema2_span = 120
        self.slow_span = 1800
        self.trade_band = 0.30

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).to_numpy(dtype=np.float64).reshape(-1, 1)
        denom = 0.5 * np.maximum(n - 1.0, 1.0)
        return ((r - 0.5 * (n + 1.0)) / denom).fillna(0.0)

    def _design(self, features: pd.DataFrame):
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}

        c1 = r[1] ** 3 - 0.6 * r[1]
        c2 = r[2] ** 3 - 0.6 * r[2]
        c3 = r[3] ** 3 - 0.6 * r[3]
        c4 = r[4] ** 3 - 0.6 * r[4]

        blocks = {
            "s36": self._csrank(g[3] - g[6]),
            "s15": self._csrank(g[1] - g[5]),
            "s45": self._csrank(g[4] - g[5]),
            "s26": self._csrank(g[2] - g[6]),
            "curv_135": self._csrank(g[1] - 2.0 * g[3] + g[5]),
            "curv_246": self._csrank(g[2] - 2.0 * g[4] + g[6]),
            "i35_1": (r[3] - r[5]) * r[1],
            "i46_2": (r[4] - r[6]) * r[2],
            "i12_3": (r[1] - r[2]) * r[3],
            "i25_4": (r[2] - r[5]) * r[4],
            "cubic_34": self._csrank(c3 - c4),
            "cubic_12": self._csrank(c1 - c2),
            "r1": r[1],
            "r3": r[3],
        }

        tickers = sorted(blocks["s36"].columns, key=lambda c: int(c.split(".")[-1]))
        X = np.hstack(
            [b[tickers].to_numpy(dtype=np.float64).reshape(-1, 1) for b in blocks.values()]
        )
        return X, tickers, blocks["s36"].index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._design(features)
        y_df = target[tickers].sub(target[tickers].mean(axis=1), axis=0)
        y = y_df.to_numpy(dtype=np.float64).reshape(-1)

        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X_ok, y_ok = X[ok], y[ok]
        if X_ok.shape[0] < 500:
            X_ok = np.nan_to_num(X, nan=0.0)
            y_ok = np.nan_to_num(y, nan=0.0)

        dtrain = xgb.DMatrix(X_ok, label=y_ok)
        self.models = [
            xgb.train(dict(self.params, seed=s), dtrain, num_boost_round=self.n_rounds)
            for s in self.seeds
        ]

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, tickers, index = self._design(features)
        dtest = xgb.DMatrix(np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0))

        raw = np.mean([m.predict(dtest) for m in self.models], axis=0)
        pred = pd.DataFrame(raw.reshape(-1, len(tickers)), index=index, columns=tickers)
        pred = pred.sub(pred.mean(axis=1), axis=0).fillna(0.0)

        lp1 = pred.ewm(span=self.ema1_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.ema2_span, min_periods=1).mean()
        slow = lp2.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        signal = (lp2 - slow).fillna(0.0)

        p = signal.sub(signal.mean(axis=1), axis=0).fillna(0.0)
        scale = p.std(axis=1).replace(0.0, np.nan)
        z = p.div(scale, axis=0).fillna(0.0).clip(-3.0, 3.0)
        target_pos = np.sign(z) * (z.abs() ** 1.40)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

        arr = np.asarray(target_pos.values, dtype=np.float64)
        n_rows = arr.shape[0]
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
