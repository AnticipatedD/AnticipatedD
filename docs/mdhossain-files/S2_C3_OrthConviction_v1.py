import warnings
import numpy as np
import pandas as pd
import xgboost as xgb
from predictor import Predictor

warnings.filterwarnings("ignore")


class MyPredictor(Predictor):
    def __init__(self):
        self.models = []
        self.seeds = (11, 29, 53)
        self.params = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 0.015,
            "max_depth": 2,
            "eta": 0.03,
            "subsample": 0.75,
            "colsample_bytree": 0.70,
            "min_child_weight": 928,
            "reg_lambda": 22.0,
            "reg_alpha": 2.0,
            "verbosity": 0,
            "nthread": 4,
        }
        self.n_rounds = 28
        self.ema1_span = 180
        self.ema2_span = 120
        self.slow_span = 1800
        self.trade_band = 0.27

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).values.reshape(-1, 1)
        return ((r - 0.5 * (n + 1.0)) / (0.5 * np.maximum(n - 1.0, 1.0))).fillna(0.0)

    @staticmethod
    def _orthogonalize(target_df: pd.DataFrame, basis_df: pd.DataFrame) -> pd.DataFrame:
        t0 = target_df.sub(target_df.mean(axis=1), axis=0).fillna(0.0)
        b0 = basis_df.sub(basis_df.mean(axis=1), axis=0).fillna(0.0)
        num = (t0 * b0).sum(axis=1)
        den = (b0 * b0).sum(axis=1).replace(0.0, np.nan)
        beta = (num / den).fillna(0.0)
        return t0.sub(b0.mul(beta, axis=0), axis=0).fillna(0.0)

    def _blocks(self, features: pd.DataFrame) -> dict[str, pd.DataFrame]:
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        tickers = sorted(g[1].columns, key=lambda c: int(c.split(".")[-1]))
        index = g[1].index

        g = {i: g[i][tickers] for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}

        # Two-vector basis spanning the occupied pot neighborhood
        b1 = g[2] - g[4]
        b2 = self._orthogonalize(r[6], b1)

        def orth_rank(df: pd.DataFrame) -> pd.DataFrame:
            v = self._orthogonalize(self._orthogonalize(df, b1), b2)
            return self._csrank(v)

        # Cross-feature dispersion per asset (contemporaneous)
        r_stack = np.stack([r[i].to_numpy(dtype=np.float64) for i in range(1, 7)], axis=0)
        cs_disp = self._csrank(pd.DataFrame(r_stack.std(axis=0), index=index, columns=tickers))

        return {
            "o_13": orth_rank(g[1] - g[3]),
            "o_35": orth_rank(g[3] - g[5]),
            "o_15": orth_rank(g[1] - g[5]),
            "o_12": orth_rank(g[1] - g[2]),
            "i13_5": orth_rank((r[1] - r[3]) * r[5]),
            "i35_1": orth_rank((r[3] - r[5]) * r[1]),
            "i14_5": orth_rank((r[1] - r[4]) * r[5]),
            "d_1": orth_rank(r[1] * cs_disp),
            "d_3": orth_rank(r[3] * (1.0 - cs_disp)),
            "o_r5": orth_rank(r[5]),
            "o_r1": orth_rank(r[1]),
        }

    def _design(self, features: pd.DataFrame):
        b = self._blocks(features)
        tickers = list(b["o_13"].columns)
        X = np.hstack([d[tickers].values.reshape(-1, 1) for d in b.values()])
        return X, tickers, b["o_13"].index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._design(features)
        y = target[tickers].values.reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        if int(ok.sum()) < 20:
            return

        dtrain = xgb.DMatrix(X[ok], label=y[ok])
        self.models = []
        for s in self.seeds:
            p = dict(self.params, seed=s)
            self.models.append(
                xgb.train(p, dtrain, num_boost_round=self.n_rounds)
            )

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        orig_cols = list(features["Feature.1"].columns)
        X, tickers, index = self._design(features)
        if len(index) == 0 or not self.models:
            return pd.DataFrame(0.0, index=index, columns=orig_cols, dtype=np.float64)

        dtest = xgb.DMatrix(np.nan_to_num(X, nan=0.0))
        raw = np.mean([m.predict(dtest) for m in self.models], axis=0)
        pred = pd.DataFrame(raw.reshape(-1, len(tickers)), index=index, columns=tickers)

        lp1 = pred.ewm(span=self.ema1_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.ema2_span, min_periods=1).mean()
        slow = lp2.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        signal = (lp2 - slow).fillna(0.0)

        p = signal.sub(signal.mean(axis=1), axis=0).fillna(0.0)
        scale = p.std(axis=1).replace(0.0, np.nan)
        z = p.div(scale, axis=0).fillna(0.0).clip(-3.0, 3.0)
        target_pos = np.sign(z) * (z.abs() ** 1.40)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

        arr = target_pos.values
        n_rows, _ = arr.shape
        held = np.zeros_like(arr)
        if n_rows > 2:
            curr = arr[0].copy()
            held[0] = curr
            band = self.trade_band
            for t in range(1, n_rows):
                diff = arr[t] - curr
                move = np.sign(diff) * np.maximum(np.abs(diff) - band, 0.0)
                curr = curr + move
                held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)[orig_cols]
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0)
