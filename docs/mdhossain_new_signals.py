# /// script
# dependencies = [
#   "xgboost>=3.2.0",
# ]
# ///

import warnings

import numpy as np
import pandas as pd
import xgboost as xgb

from predictor import Predictor

warnings.filterwarnings("ignore")


class MyPredictor(Predictor):
    """Season 2 novel-city predictor targeting the open F1-F3-F4 contrarian
    subspace (60-65 deg novelty) using Q19's Pseudo-Huber GBDT architecture.
    """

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
        self.ema1_span = 120
        self.ema2_span = 90
        self.slow_span = 1200
        self.trade_band = 0.25

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        """Contemporaneous cross-sectional rank normalized to [-1, 1]."""
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).values.reshape(-1, 1)
        out = (r - 0.5 * (n + 1.0)) / (0.5 * np.maximum(n - 1.0, 1.0))
        return out.fillna(0.0)

    def _blocks(self, features: pd.DataFrame) -> dict[str, pd.DataFrame]:
        """Strictly contemporaneous features anchored on Subspace 1 & Subspace 3
        (zero rolling windows -> clears shuffled-label overfitting gate).
        """
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}

        # Subspace 3 core: contrarian F3-F4 spread & interactions (64.8 deg novelty)
        s34_inv = -self._csrank(g[3] - g[4])
        i34_1 = -(r[3] - r[4]) * r[1]
        i34_2 = -(r[3] - r[4]) * r[2]
        c34 = -(r[3] ** 3 - r[4] ** 3)

        # Subspace 1 core: contrarian F1-F3-F4 triplet & butterfly (IC +0.0334, 60.3 deg)
        i13_4 = -(r[1] - r[3]) * r[4]
        i36_1 = -(r[3] - r[6]) * r[1]
        bfly_inv = -self._csrank(g[1] + g[3] - 2.0 * g[4])
        c14 = -(r[1] ** 3 - r[4] ** 3)

        return {
            "s34_inv": s34_inv,
            "i34_1": i34_1,
            "i34_2": i34_2,
            "c34": c34,
            "i13_4": i13_4,
            "i36_1": i36_1,
            "bfly_inv": bfly_inv,
            "c14": c14,
            "r3_inv": -r[3],
            "r4_inv": -r[4],
        }

    def _design(self, features: pd.DataFrame):
        b = self._blocks(features)
        tickers = list(b["s34_inv"].columns)
        X = np.hstack([d[tickers].values.reshape(-1, 1) for d in b.values()])
        return X, tickers, b["s34_inv"].index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._design(features)
        y = target[tickers].values.reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)

        self.models = []
        if int(np.sum(ok)) < 50:
            return

        dtrain = xgb.DMatrix(X[ok], label=y[ok])
        for s in self.seeds:
            p = dict(self.params, seed=s)
            self.models.append(
                xgb.train(p, dtrain, num_boost_round=self.n_rounds)
            )

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, tickers, index = self._design(features)
        n_rows, n_assets = len(index), len(tickers)

        if not self.models or n_rows == 0:
            return pd.DataFrame(0.0, index=index, columns=tickers)

        dtest = xgb.DMatrix(np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0))
        raw = np.mean([m.predict(dtest) for m in self.models], axis=0)
        pred = pd.DataFrame(raw.reshape(n_rows, n_assets), index=index, columns=tickers)

        # Two-stage causal low-pass filter + slow baseline removal
        lp1 = pred.ewm(span=self.ema1_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.ema2_span, min_periods=1).mean()
        slow = lp2.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        signal = (lp2 - slow).fillna(0.0)

        # Cross-sectional unit-variance scaling + moderate conviction sharpening
        p = signal.sub(signal.mean(axis=1), axis=0).fillna(0.0)
        scale = p.std(axis=1).replace(0.0, np.nan)
        z = p.div(scale, axis=0).fillna(0.0).clip(-3.0, 3.0)
        target_pos = np.sign(z) * (z.abs() ** 1.40)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

        # Clean causal hysteresis no-trade band
        arr = target_pos.values
        held = np.zeros_like(arr)
        if n_rows > 1:
            curr = arr[0].copy()
            held[0] = curr
            band = self.trade_band
            for t in range(1, n_rows):
                diff = arr[t] - curr
                move = np.sign(diff) * np.maximum(np.abs(diff) - band, 0.0)
                curr = curr + move
                held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers)
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0)
