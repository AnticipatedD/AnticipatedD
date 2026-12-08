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
        return np.tanh(0.67 * z)

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).values.reshape(-1, 1)
        out = (r - 0.5 * (n + 1.0)) / (0.5 * np.maximum(n - 1.0, 1.0))
        return out.fillna(0.0)

    @staticmethod
    def _orthogonalize(target_df: pd.DataFrame, basis_df: pd.DataFrame) -> pd.DataFrame:
        num = (target_df * basis_df).sum(axis=1)
        den = (basis_df * basis_df).sum(axis=1).replace(0.0, np.nan)
        beta = (num / den).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        return target_df.sub(basis_df.mul(beta, axis=0), axis=0)

    def _design(self, features: pd.DataFrame):
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        t = {i: self._robust_tanh(g[i]) for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}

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
        index = rat_14.index
        # Crowded linear pot basis (T x J DataFrame) to project orthogonal against
        pot_basis = (r[5] + r[6] + self._csrank(g[2] - g[4]))[tickers]

        X = np.hstack([b[tickers].values.reshape(-1, 1) for b in blocks])
        return X, pot_basis, tickers, index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, _, tickers, _ = self._design(features)
        y = target[tickers].values.reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)

        self.models = []
        if int(np.sum(ok)) < 50:
            return

        X_ok = X[ok]
        y_ok = y[ok]
        for s in self.seeds:
            model = HistGradientBoostingRegressor(**self.hgb_params, random_state=s)
            model.fit(X_ok, y_ok)
            self.models.append(model)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, pot_basis, tickers, index = self._design(features)
        n_rows, n_assets = len(index), len(tickers)

        if not self.models or n_rows == 0:
            return pd.DataFrame(0.0, index=index, columns=tickers)

        X_clean = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        raw = np.mean([m.predict(X_clean) for m in self.models], axis=0)
        pred = pd.DataFrame(raw.reshape(n_rows, n_assets), index=index, columns=tickers)

        pred_orth = self._orthogonalize(pred, pot_basis)
        pred = 0.88 * pred_orth + 0.12 * pred

        lp1 = pred.ewm(span=self.ema1_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.ema2_span, min_periods=1).mean()
        slow = lp2.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        signal = (lp2 - slow).fillna(0.0)

        p = signal.sub(signal.mean(axis=1), axis=0).fillna(0.0)
        scale = p.std(axis=1).replace(0.0, np.nan)
        target_pos = p.div(scale, axis=0).fillna(0.0).clip(-2.2, 2.2)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

        arr = np.asarray(target_pos.values, dtype=np.float64)
        held = arr.copy()
        if n_rows > 0:
            curr = arr[0].copy()
            for t in range(1, n_rows):
                diff = arr[t] - curr
                curr = curr + np.sign(diff) * np.maximum(np.abs(diff) - self.trade_band, 0.0)
                held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0)
