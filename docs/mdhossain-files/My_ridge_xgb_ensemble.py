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
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}
        cs_disp = sum(g[i].std(axis=1).fillna(0.0) for i in range(1, 7)) / 6.0

        d24 = g - g
        s24 = self._csrank(d24)
        s12 = self._csrank(self._orthogonalize(g - g, d24))
        s13 = self._csrank(self._orthogonalize(g - g, d24))
        s35 = self._csrank(self._orthogonalize(g - g, d24))
        s46 = self._csrank(self._orthogonalize(g - g, d24))

        blocks = [
            r,
            r,
            r,
            r,
            r,
            r,
            s24,
            s12,
            s13,
            s35,
            s46,
            self._csrank((r - r) * r),
            self._csrank((r - r) * r),
            self._csrank((r - r) * r),
            self._csrank(r * r),
        ]

        tickers = list(r.columns)
        X = np.hstack([b[tickers].values.reshape(-1, 1) for b in blocks])
        return X, tickers, r.index, cs_disp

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

        # 80% Ridge rank core + 20% shallow boosted trees (per Ismam Tabriz's blog architecture)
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
            curr = arr.copy()
            band = self.trade_band
            for t in range(1, n_rows):
                diff = arr[t] - curr
                move = np.sign(diff) * np.maximum(np.abs(diff) - band, 0.0)
                curr = curr + move
                held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)
        out = out.sub(out.mean(axis=1), axis=0).fillna(0.0)
        return out.astype(np.float64)
