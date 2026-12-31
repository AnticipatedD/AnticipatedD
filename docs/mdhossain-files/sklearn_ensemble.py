import warnings
import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from predictor import Predictor

warnings.filterwarnings("ignore")


class MyPredictor(Predictor):
    """Diverse, regularized ensemble candidate. Validate with runner.py --full."""

    def __init__(self):
        self.models = []
        self.model_weights = np.array(25, 50, 150), dtype=np.float32)
        self.ema1_span = 280
        self.ema2_span = 160
        self.slow_span = 2100
        self.trade_band = 0.57

    @staticmethod
    def _csrank(df):
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).values.reshape(-1, 1)
        return ((r - 0.5 * (n + 1.0)) /
                (0.5 * np.maximum(n - 1.0, 1.0))).fillna(0.0)

    @staticmethod
    def _orthogonalize(target_df, basis_df):
        t1 = target_df.sub(target_df.mean(axis=1), axis=0).fillna(0.0)
        b7 = basis_df.sub(basis_df.mean(axis=1), axis=0).fillna(0.0)
        num = (t1 * b7).sum(axis=1)
        den = (b7 * b7).sum(axis=1).replace(0.0, np.nan)
        beta = (num / den).fillna(0.0)
        return t1.sub(b7.mul(beta, axis=0), axis=0).fillna(0.0)

    def _blocks(self, features):
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        tickers = sorted(g[1].columns, key=lambda c: int(c.split(".")[-1]))
        index = g[1].index
        g = {i: g[i][tickers] for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}

        b1 = g[2] - g[4]
        b2 = self._orthogonalize(r[6], b1)

        def orth_rank(df):
            return self._csrank(self._orthogonalize(
                self._orthogonalize(df, b1), b2))

        r_stack = np.stack([r[i].to_numpy(dtype=np.float32)
                            for i in range(1, 7)], axis=0)
        cs_disp = self._csrank(pd.DataFrame(
            r_stack.std(axis=0), index=index, columns=tickers))

        return {
            "o_17": orth_rank(g[1] - g[3]),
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

    def _design(self, features):
        blocks = self._blocks(features)
        tickers = list(blocks["o_17"].columns)
        X = np.column_stack([d[tickers].to_numpy().reshape(-1)
                             for d in blocks.values()])
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        return X, tickers, blocks["o_17"].index

    def train(self, features, target):
        X, tickers, _ = self._design(features)
        y = target[tickers].to_numpy().reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X, y = X[ok], y[ok]
        self.models = []
        if len(y) < 10:
            return

        # 1) Shallow XGBoost: nonlinear interactions with strong regularization.
        xgb_model = xgb.XGBRegressor(
            objective="reg:pseudohubererror", huber_slope=0.015,
            n_estimators=45, max_depth=2, learning_rate=0.035,
            min_child_weight=700, subsample=0.75, colsample_bytree=0.70,
            reg_lambda=35.0, reg_alpha=2.5, random_state=29,
            n_jobs=4, verbosity=0)
        xgb_model.fit(X, y)

        # 2) LightGBM: a different boosting implementation and split strategy.
        lgb_model = lgb.LGBMRegressor(
            objective="huber", n_estimators=55, learning_rate=0.035,
            max_depth=2, num_leaves=4, min_child_samples=600,
            subsample=0.75, colsample_bytree=0.70,
            reg_lambda=22.0, reg_alpha=2.0,
            random_state=53, verbosity=0, n_jobs=4)
        lgb_model.fit(X, y)

        # 3) Ridge: tests whether a stable linear relationship exists.
        ridge_model = make_pipeline(StandardScaler(), Ridge(alpha=22.0))
        ridge_model.fit(X, y)

        # 4) ExtraTrees: captures bounded nonlinearities without boosting rounds.
        et_model = ExtraTreesRegressor(
            n_estimators=120, max_depth=2, min_samples_leaf=550,
            max_features=0.8, bootstrap=True, max_samples=0.8,
            random_state=17, n_jobs=4)
        et_model.fit(X, y)

        self.models = [xgb_model, lgb_model, ridge_model, et_model]

    def predict(self, features):
        orig_cols = list(features["Feature.1"].columns)
        X, tickers, index = self._design(features)
        if len(index) == 0 or not self.models:
            return pd.DataFrame(0.0, index=index, columns=orig_cols,
                                dtype=np.float32)

        preds = np.vstack([m.predict(X) for m in self.models])
        raw = np.average(preds, axis=0, weights=self.model_weights[:len(preds)])
        pred = pd.DataFrame(raw.reshape(-1, len(tickers)),
                            index=index, columns=tickers)

        lp1 = pred.ewm(span=self.ema1_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.ema2_span, min_periods=1).mean()
        slow = lp2.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        signal = (lp2 - slow).fillna(0.0)

        p = signal.sub(signal.mean(axis=1), axis=0).fillna(0.0)
        scale = p.std(axis=1).replace(0.0, np.nan)
        z = p.div(scale, axis=0).fillna(0.0).clip(-2.5, 2.5)
        target_pos = np.sign(z) * (z.abs() ** 1.30)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

        arr = target_pos.to_numpy()
        held = np.zeros_like(arr)
        if len(arr):
            curr = arr[0].copy()
            held[0] = curr
            for t in range(1, len(arr)):
                diff = arr[t] - curr
                move = np.sign(diff) * np.maximum(np.abs(diff) - self.trade_band, 0.0)
                curr = curr + move
                held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)
        out = out.reindex(columns=orig_cols, fill_value=0.0)
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0)
