import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from predictor import Predictor

warnings.filterwarnings("ignore")

class MyPredictor(Predictor):
    # Rotate PAIR_SET across 1..6 to generate distinct, un-attenuated quality cities
    PAIR_SET = 1

    def __init__(self):
        self.pair_set = int(self.PAIR_SET)
        self.lgb_models = []
        self.xgb_models = []
        self.seeds = [31, 89, 173]

        self.lgb_params = {
            "objective": "huber",
            "alpha": 0.015,
            "boosting_type": "gbdt",
            "num_leaves": 5,
            "max_depth": 2,
            "learning_rate": 0.032,
            "subsample": 0.72,
            "subsample_freq": 1,
            "colsample_bytree": 0.78,
            "min_child_samples": 972,
            "reg_alpha": 2.0,
            "reg_lambda": 25.0,
            "n_estimators": 45,
            "n_jobs": 4,
            "verbose": -1,
        }

        self.xgb_params = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 0.0l5,
            "max_depth": 2,
            "eta": 0.035,
            "subsample": 0.75,
            "colsample_bytree": 0.72,
            "min_child_weight": 928,
            "reg_lambda": 15.0,
            "reg_alpha": 1.0,
            "verbosity": 0,
            "nthread": 4,
        }
        self.xgb_rounds = 27

        self.ema1_span = 180
        self.ema2_span = 115
        self.slow_span = 1880
        self.trade_band = 0.32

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
        return ((r - 0.5 * (n + 1.0)) / (0.5 * np.maximum(n - 1.0, 1.0))).fillna(0.0)

    def _design(self, features: pd.DataFrame):
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        tickers = sorted(g[1].columns, key=lambda c: int(c.split(".")[-1]))
        index = g[1].index

        t = {i: self._robust_tanh(g[i][tickers]) for i in range(1, 7)}
        r = {i: self._csrank(g[i][tickers]) for i in range(1, 7)}

        # Disjoint feature-pair configurations (preserves full raw IC without Gram-Schmidt attenuation)
        pair_configs = {
            1: ((1, 4), (2, 3), (4, 6), 5, 108),  # Outer/inner cross-spreads + F5 velocity
            2: ((2, 5), (3, 6), (1, 6), 4, 144),  # Cross-diagonal spreads + F4 velocity
            3: ((1, 3), (4, 5), (2, 6), 1, 96),   # Odd/even spreads + F1 velocity
            4: ((3, 4), (1, 2), (5, 6), 3, 168),  # Adjacent-pair spreads + F3 velocity
            5: ((1, 6), (2, 5), (3, 4), 2, 120),  # Symmetric mirror spreads + F2 velocity
            6: ((2, 6), (1, 4), (3, 5), 6, 156),  # High-order cross spreads + F6 velocity
        }
        (a1, b1), (a2, b2), (a3, b3), vel_idx, vel_span = pair_configs[(self.pair_set - 1) % 6 + 1]

        energy = (t[a1].abs() + t[b2].abs() + t[b3].abs()) / 3.0
        rat_1 = self._csrank((t[a1] - t[b1]) / (0.5 + energy))
        rat_2 = self._csrank((t[a2] - t[b2]) / (0.5 + energy))
        rat_3 = self._csrank((t[a3] - t[b3]) / (0.5 + energy))

        geom_1 = np.sign(t[a1] - t[b1]) * np.sqrt((t[a1] - t[b1]).abs() * r[b3].abs())
        geom_2 = np.sign(t[a2] - t[b2]) * np.sqrt((t[a2] - t[b2]).abs() * r[a3].abs())
        vel_f = self._csrank(r[vel_idx] - r[vel_idx].ewm(span=vel_span, min_periods=1).mean())

        blocks = [
            rat_1,
            rat_2,
            rat_3,
            geom_1,
            geom_2,
            vel_f,
            t[a1] * t[b3],
            t[a2] * t[b1],
            r[b3] - r[a3],
            t[vel_idx],
        ]

        X = np.hstack([b.values.reshape(-1, 1) for b in blocks])
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        return X, tickers, index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._design(features)
        y = target[tickers].values.reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X_ok, y_ok = X[ok], y[ok]

        self.lgb_models = []
        self.xgb_models = []
        dtrain = xgb.DMatrix(X_ok, label=y_ok)

        for s in self.seeds:
            est = lgb.LGBMRegressor(**dict(self.lgb_params, random_state=s))
            est.fit(X_ok, y_ok)
            self.lgb_models.append(est)

            bst = xgb.train(
                dict(self.xgb_params, seed=s),
                dtrain,
                num_boost_round=self.xgb_rounds,
            )
            self.xgb_models.append(bst)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        assert len(self.lgb_models) > 0 and len(self.xgb_models) > 0
        X, tickers, index = self._design(features)
        orig_cols = list(features["Feature.1"].columns)

        if len(index) == 0:
            return pd.DataFrame(0.0, index=index, columns=orig_cols)

        raw_lgb = np.mean([m.predict(X) for m in self.lgb_models], axis=0)
        raw_xgb = np.mean([m.predict(xgb.DMatrix(X)) for m in self.xgb_models], axis=0)

        raw = 0.78 * raw_lgb + 0.22 * raw_xgb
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

        arr = np.asarray(target_pos.values, dtype=np.float64)
        n_rows, _ = arr.shape
        held = arr.copy()
        if n_rows > 2:
            curr = arr[0].copy()
            band = self.trade_band
            for t in range(1, n_rows):
                diff = arr[t] - curr
                move = np.sign(diff) * np.maximum(np.abs(diff) - band, 0.0)
                curr = curr + move
                held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)[orig_cols]
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0)
