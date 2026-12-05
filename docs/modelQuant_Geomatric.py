import warnings
import numpy as np
import pandas as pd
import xgboost as xgb
from predictor import Predictor

warnings.filterwarnings("ignore")


class MyPredictor(Predictor):
    def __init__(self):
        self.models = []
        self.seeds = (319, 887, 1741)
        self.params = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 0.015,
            "max_depth": 2,
            "eta": 0.03,
            "subsample": 0.75,
            "colsample_bytree": 0.70,
            "min_child_weight": 928,
            "reg_lambda": 24.0,
            "reg_alpha": 2.5,
            "verbosity": 0,
            "nthread": 4,
        }
        self.n_rounds = 28
        self.ema1_span = 96
        self.ema2_span = 64
        self.slow_span = 1200
        self.trade_band = 0.22

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).to_numpy(dtype=np.float64).reshape(-1, 1)
        denom = 0.5 * np.maximum(n - 1.0, 1.0)
        return ((r - 0.5 * (n + 1.0)) / denom).fillna(0.0)

    @staticmethod
    def _cs_tanh(df: pd.DataFrame) -> pd.DataFrame:
        med = df.median(axis=1)
        mad = df.sub(med, axis=0).abs().median(axis=1)
        scale = (1.4826 * mad).replace(0.0, np.nan)
        z = df.sub(med, axis=0).div(scale, axis=0).fillna(0.0).clip(-4.0, 4.0)
        return np.tanh(z)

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
        t = {i: self._cs_tanh(g[i]) for i in range(1, 7)}

        d24 = g[2] - g[4]
        s24 = self._csrank(d24)
        s12 = self._csrank(self._orthogonalize(g[1] - g[2], d24))
        s13 = self._csrank(self._orthogonalize(g[1] - g[3], d24))
        s35 = self._csrank(self._orthogonalize(g[3] - g[5], d24))

        blocks = {
            "s24": s24,
            "s12": s12,
            "s13": s13,
            "s35": s35,
            "t24": self._csrank(t[2] - t[4]),
            "t13": self._csrank(t[1] - t[3]),
            "i23_6": (r[2] - r[3]) * r[6],
            "i24_5": (r[2] - r[4]) * r[5],
            "i14_6": (r[1] - r[4]) * r[6],
            "i13_5": (r[1] - r[3]) * r[5],
            "i35_6": (r[3] - r[5]) * r[6],
            "sq_56": (r[5] ** 2) - (r[6] ** 2),
        }

        tickers = sorted(s24.columns, key=lambda c: int(c.split(".")[-1]))
        X = np.hstack(
            [b[tickers].to_numpy(dtype=np.float64).reshape(-1, 1) for b in blocks.values()]
        )
        anchor_bases = [r[5][tickers].fillna(0.0), r[6][tickers].fillna(0.0)]
        return X, anchor_bases, tickers, s24.index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, _, tickers, _ = self._design(features)
        y_df = target[tickers].sub(target[tickers].mean(axis=1), axis=0)
        y = y_df.to_numpy(dtype=np.float64).reshape(-1)

        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X_ok, y_ok = X[ok], y[ok]
        if X_ok.shape[0] < 50:
            X_ok = np.nan_to_num(X, nan=0.0)
            y_ok = np.nan_to_num(y, nan=0.0)

        dtrain = xgb.DMatrix(X_ok, label=y_ok)
        self.models = [
            xgb.train(dict(self.params, seed=s), dtrain, num_boost_round=self.n_rounds)
            for s in self.seeds
        ]

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, anchor_bases, tickers, index = self._design(features)
        dtest = xgb.DMatrix(np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0))

        raw = np.mean([m.predict(dtest) for m in self.models], axis=0)
        pred = pd.DataFrame(raw.reshape(-1, len(tickers)), index=index, columns=tickers)
        pred = pred.sub(pred.mean(axis=1), axis=0).fillna(0.0)

        orth = pred.copy()
        for basis in anchor_bases:
            orth = self._orthogonalize(orth, basis)
        pred = 0.85 * orth + 0.15 * pred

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
