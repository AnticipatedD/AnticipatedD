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
from sklearn.ensemble import HistGradientBoostingRegressor
from predictor import Predictor

warnings.filterwarnings("ignore")


class MyPredictor(Predictor):
    def __init__(self):
        self.models = []
        self.seeds = (13, 47, 101, 181)
        self.hgb_params = {
            "loss": "absolute_error",
            "max_iter": 45,
            "learning_rate": 0.035,
            "max_leaf_nodes": 6,
            "max_depth": 3,
            "min_samples_leaf": 1000,
            "l2_regularization": 30.0,
            "max_bins": 64,
        }
        self.ema1_span = 210
        self.ema2_span = 140
        self.slow_span = 1850
        self.trade_band = 0.35

    @staticmethod
    def _robust_tanh(df: pd.DataFrame) -> pd.DataFrame:
        med = df.median(axis=1)
        mad = (df.sub(med, axis=0)).abs().median(axis=1).replace(0.0, np.nan)
        z = df.sub(med, axis=0).div(1.4826 * mad, axis=0).fillna(0.0)
        return np.tanh(0.70 * z)

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).values.reshape(-1, 1)
        return (r - 0.5 * (n + 1.0)) / (0.5 * np.maximum(n - 1.0, 1.0))

    @staticmethod
    def _orthogonalize(target_df: pd.DataFrame, basis_df: pd.DataFrame) -> pd.DataFrame:
        num = (target_df * basis_df).sum(axis=1)
        den = (basis_df * basis_df).sum(axis=1).replace(0.0, np.nan)
        beta = (num / den).fillna(0.0)
        return target_df.sub(basis_df.mul(beta, axis=0), axis=0)

    def _design(self, features: pd.DataFrame):
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        t = {i: self._robust_tanh(g[i]) for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}

        cs_disp = sum(g[i].std(axis=1).fillna(0.0) for i in range(1, 7)) / 6.0
        energy = (t[1].abs() + t[2].abs() + t[3].abs() + t[4].abs()) / 4.0

        rat_14 = self._csrank((t[1] - t[4]) / (0.5 + energy))
        rat_23 = self._csrank((t[2] - t[3]) / (0.5 + energy))
        orth_23 = self._csrank(self._orthogonalize(t[2] - t[3], t[1] - t[4]))
        harm_56 = self._csrank((2.0 * t[5] * t[6]) / (t[5].abs() + t[6].abs() + 0.35))

        geom_146 = np.sign(t[1] - t[4]) * np.sqrt((t[1] - t[4]).abs() * r[6].abs())
        geom_235 = np.sign(t[2] - t[3]) * np.sqrt((t[2] - t[3]).abs() * r[5].abs())

        blocks = [
            rat_14,
            rat_23,
            orth_23,
            harm_56,
            geom_146,
            geom_235,
            t[2] * t[6],
            r[6] - r[5],
            r[6],
        ]

        tickers = list(rat_14.columns)
        X = np.hstack([b[tickers].values.reshape(-1, 1) for b in blocks])
        return X, tickers, rat_14.index, cs_disp

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _, _ = self._design(features)
        y = target[tickers].values.reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X_ok, y_ok = X[ok], y[ok]

        self.models = []
        for s in self.seeds:
            hgb = HistGradientBoostingRegressor(**dict(self.hgb_params, random_state=s))
            hgb.fit(X_ok, y_ok)
            self.models.append(hgb)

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
