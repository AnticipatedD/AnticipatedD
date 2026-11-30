# /// script
# dependencies = [
#   "scikit-learn>=1.3",
#   "xgboost>=2.0",
#   "numpy",
#   "pandas",
# ]
# ///

import warnings
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import Ridge
from predictor import Predictor

warnings.filterwarnings("ignore")


class MyPredictor(Predictor):
    def __init__(self):
        self.ridge = Ridge(alpha=180.0, fit_intercept=False)
        self.xgb_models = []
        self.seeds = (11, 42, 97, 173)
        self.xgb_params = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 0.02,
            "max_depth": 2,
            "eta": 0.03,
            "subsample": 0.80,
            "colsample_bytree": 0.75,
            "min_child_weight": 920,
            "reg_lambda": 25.0,
            "reg_alpha": 2.0,
            "verbosity": 0,
            "nthread": 4,
        }
        self.xgb_rounds = 28
        self.ema1_span = 195
        self.ema2_span = 130
        self.slow_span = 1800
        self.trade_band = 0.34

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        return (df.rank(axis=1, pct=True, method="average") - 0.5).fillna(0.0)

    @staticmethod
    def _orthogonalize(target_df: pd.DataFrame, basis_df: pd.DataFrame) -> pd.DataFrame:
        num = (target_df * basis_df).sum(axis=1)
        den = (basis_df * basis_df).sum(axis=1).replace(0.0, np.nan)
        beta = (num / den).fillna(0.0)
        return target_df.sub(basis_df.mul(beta, axis=0), axis=0)

    def _design(self, features: pd.DataFrame):
        g1 = features["Feature.1"]
        g2 = features["Feature.2"]
        g3 = features["Feature.3"]
        g4 = features["Feature.4"]
        g5 = features["Feature.5"]
        g6 = features["Feature.6"]

        r1 = self._csrank(g1)
        r2 = self._csrank(g2)
        r3 = self._csrank(g3)
        r4 = self._csrank(g4)
        r5 = self._csrank(g5)
        r6 = self._csrank(g6)

        cs_disp = (
            g1.std(axis=1).fillna(0.0)
            + g2.std(axis=1).fillna(0.0)
            + g3.std(axis=1).fillna(0.0)
            + g4.std(axis=1).fillna(0.0)
            + g5.std(axis=1).fillna(0.0)
            + g6.std(axis=1).fillna(0.0)
        ) / 6.0

        d24 = g2 - g4
        s24 = self._csrank(d24)
        s12 = self._csrank(self._orthogonalize(g1 - g2, d24))
        s13 = self._csrank(self._orthogonalize(g1 - g3, d24))
        s35 = self._csrank(self._orthogonalize(g3 - g5, d24))
        s46 = self._csrank(self._orthogonalize(g4 - g6, d24))

        blocks = [
            r1,
            r2,
            r3,
            r4,
            r5,
            r6,
            s24,
            s12,
            s13,
            s35,
            s46,
            self._csrank((r2 - r3) * r6),
            self._csrank((r1 - r3) * r5),
            self._csrank((r1 - r4) * r6),
            self._csrank(r5 * r6),
        ]

        tickers = list(r1.columns)
        X = np.hstack([b[tickers].values.reshape(-1, 1) for b in blocks])
        return X, tickers, r1.index, cs_disp

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _, _ = self._design(features)
        y_rank = self._csrank(target[tickers])
        y = y_rank.values.reshape(-1)

        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X_ok = np.nan_to_num(X[ok], nan=0.0)
        y_ok = y[ok]

        self.ridge.fit(X_ok, y_ok)

        dtrain = xgb.DMatrix(X_ok, label=y_ok)
        self.xgb_models = []
        for s in self.seeds:
            p = dict(self.xgb_params, seed=s)
            self.xgb_models.append(xgb.train(p, dtrain, num_boost_round=self.xgb_rounds))

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        assert len(self.xgb_models) > 0
        X, tickers, index, cs_disp = self._design(features)
        X_clean = np.nan_to_num(X, nan=0.0)

        raw_ridge = self.ridge.predict(X_clean)
        raw_xgb = np.mean([m.predict(xgb.DMatrix(X_clean)) for m in self.xgb_models], axis=0)

        raw = 0.80 * raw_ridge + 0.20 * raw_xgb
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
