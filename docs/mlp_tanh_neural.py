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
from sklearn.neural_network import MLPRegressor
from predictor import Predictor

warnings.filterwarnings("ignore")


class MyPredictor(Predictor):
    def __init__(self):
        self.models = []
        self.seeds = (17, 53, 109)
        self.mlp_params = {
            "hidden_layer_sizes": (16, 8),
            "activation": "tanh",
            "solver": "adam",
            "alpha": 12.0,
            "batch_size": 2048,
            "learning_rate_init": 0.0015,
            "max_iter": 18,
            "early_stopping": True,
            "validation_fraction": 0.1,
            "n_iter_no_change": 4,
        }
        self.ema1_span = 200
        self.ema2_span = 135
        self.slow_span = 1800
        self.trade_band = 0.34

    @staticmethod
    def _robust_tanh(df: pd.DataFrame) -> pd.DataFrame:
        med = df.median(axis=1)
        mad = (df.sub(med, axis=0)).abs().median(axis=1).replace(0.0, np.nan)
        z = df.sub(med, axis=0).div(1.4826 * mad, axis=0).fillna(0.0)
        return np.tanh(0.68 * z)

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).values.reshape(-1, 1)
        return (r - 0.5 * (n + 1.0)) / (0.5 * np.maximum(n - 1.0, 1.0))

    def _design(self, features: pd.DataFrame):
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        t = {i: self._robust_tanh(g[i]) for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}

        cs_disp = sum(g[i].std(axis=1).fillna(0.0) for i in range(1, 7)) / 6.0

        blocks = [
            t[1],
            t[2],
            t[3],
            t[4],
            t[5],
            t[6],
            r[2] - r[4],
            r[3] - r[1],
            r[1] - r[5],
            r[6] - r[3],
            t[2] * t[6],
            t[4] * t[6],
            t[1] * t[5],
            t[3] * t[5],
        ]

        tickers = list(t[1].columns)
        X = np.hstack([b[tickers].values.reshape(-1, 1) for b in blocks])
        return X, tickers, t[1].index, cs_disp

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _, _ = self._design(features)
        y_df = target[tickers].sub(target[tickers].mean(axis=1), axis=0)
        y = y_df.values.reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X_ok = np.nan_to_num(X[ok], nan=0.0)
        y_ok = y[ok]

        self.models = []
        for s in self.seeds:
            mlp = MLPRegressor(**dict(self.mlp_params, random_state=s))
            mlp.fit(X_ok, y_ok)
            self.models.append(mlp)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        assert len(self.models) > 0
        X, tickers, index, cs_disp = self._design(features)
        X_clean = np.nan_to_num(X, nan=0.0)

        raw = np.mean([m.predict(X_clean) for m in self.models], axis=0)
        pred = pd.DataFrame(raw.reshape(-1, len(tickers)), index=index, columns=tickers)

        lp1 = pred.ewm(span=self.ema1_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.ema2_span, min_periods=1).mean()
        slow = lp2.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        signal = (lp2 - slow).fillna(0.0)

        p = signal.sub(signal.mean(axis=1), axis=0).fillna(0.0)
        scale = p.std(axis=1).replace(0.0, np.nan)
        z = p.div(scale, axis=0).fillna(0.0).clip(-3.0, 3.0)

        disp_ref = cs_disp.shift(1).expanding(min_periods=1).median().replace(0.0, np.nan)
        disp_gate = (cs_disp / disp_ref).fillna(1.0).clip(0.50, 1.60)

        target_pos = (np.sign(z) * (z.abs() ** 1.38)).mul(disp_gate, axis=0)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

        arr = np.asarray(target_pos.values, dtype=np.float64)
        n_rows, _ = arr.shape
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
        out = out.sub(out.mean(axis=1), axis=0).fillna(0.0)
        return out.astype(np.float64)
