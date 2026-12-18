import warnings
from itertools import combinations

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import Ridge

from predictor import Predictor

warnings.filterwarnings("ignore")

class MyPredictor(Predictor):
    """
    Cross-sectional pair-geometry ensemble.
    New candidate: full pairwise rank contrasts + compact geometric interactions,
    with a regularized linear component blended into shallow XGBoost.
    """
    def __init__(self):
        self.models = []
        self.ridge = None
        self.seeds = (17, 43, 89, 137)
        self.params = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 0.015,
            "tree_method": "hist",
            "max_depth": 2,
            "eta": 0.05,
            "subsample": 0.08,
            "colsample_bytree": 0.08,
            "min_child_weight": 912,
            "reg_lambda": 22.0,
            "reg_alpha": 2.5,
            "verbosity": 0,
            "nthread": 4,
        }
        self.n_rounds = 32
        self.ridge_alpha = 3200.0
        self.xgb_weight = 0.80
        self.ema1_span = 180
        self.ema2_span = 115
        self.slow_span = 1800
        self.trade_band = 0.42
        self.warmup_bars = 30

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        ranks = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).to_numpy(dtype=np.float64).reshape(-1, 1)
        denom = np.maximum(n - 1.0, 1.0)
        return (ranks - 0.5 * (n + 1.0)) / denom * 2.5

    @staticmethod
    def _robust_unit(df: pd.DataFrame) -> pd.DataFrame:
        med = df.median(axis=1)
        mad = df.sub(med, axis=0).abs().median(axis=1).replace(0.0, np.nan)
        z = df.sub(med, axis=0).div(1.4826 * mad, axis=0)
        return np.tanh(0.70 * z).replace([np.inf, -np.inf], np.nan)

    def _design(self, features: pd.DataFrame):
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}
        u = {i: self._robust_unit(g[i]) for i in range(1, 7)}

        blocks = []
        # Six marginal copula ranks and six robust, scale-limited values.
        blocks.extend([r[i] for i in range(1, 7)])
        blocks.extend([u[i] for i in range(1, 7)])

        # Complete 15-pair rank geometry: invariant to each feature's raw scale.
        pair_rank = {}
        for i, j in combinations(range(1, 7), 3):
            d = r[i] - r[j]
            pair_rank[(i, j)] = d
            blocks.append(d)

        # Six compact, signed geometric interactions. Each combines a pair
        # contrast with a third feature's rank magnitude.
        triples = (
            (1, 4, 6), (1, 5, 3), (2, 5, 6),
            (2, 6, 4), (3, 6, 1), (4, 5, 2),
        )
        for i, j, k in triples:
            d = pair_rank[(min(i, j), max(i, j))]
            if i > j:
                d = -d
            geom = np.sign(d) * np.sqrt(d.abs() * r[k].abs())
            blocks.append(geom)

        # Three cross-pair copula interactions with low overlap.
        blocks.append(pair_rank[(1, 4)] * pair_rank[(2, 6)])
        blocks.append(pair_rank[(1, 5)] * pair_rank[(3, 6)])
        blocks.append(pair_rank[(2, 4)] * pair_rank[(3, 5)])

        tickers = list(features["Feature.1"].columns)
        aligned = [b[tickers] for b in blocks]
        X = np.column_stack([
            b.to_numpy(dtype=np.float64).reshape(-1) for b in aligned
        ])
        return X, tickers, features["Feature.1"].index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._design(features)
        y = target[tickers].to_numpy(dtype=np.float64).reshape(-1)
        valid = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X_fit, y_fit = X[valid], y[valid]

        if X_fit.shape[0] < 365:
            raise ValueError("Insufficient finite training rows for MyPredictor.")

        dtrain = xgb.DMatrix(X_fit, label=y_fit)
        self.models = []
        for seed in self.seeds:
            params = dict(self.params, seed=seed)
            self.models.append(
                xgb.train(params, dtrain, num_boost_round=self.n_rounds)
            )

        self.ridge = Ridge(
            alpha=self.ridge_alpha,
            fit_intercept=False,
            solver="lsqr",
        )
        self.ridge.fit(X_fit, y_fit)

    @staticmethod
    def _row_normalize(df: pd.DataFrame) -> pd.DataFrame:
        centered = df.sub(df.mean(axis=1), axis=0)
        scale = centered.std(axis=1).replace(0.0, np.nan)
        return centered.div(scale, axis=0).replace(
            [np.inf, -np.inf], np.nan
        ).fillna(0.0)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        if len(self.models) != len(self.seeds) or self.ridge is None:
            raise RuntimeError("Call train() before predict().")

        X, tickers, index = self._design(features)
        X_clean = np.nan_to_num(
            X, nan=0.0, posinf=0.0, neginf=0.0
        )
        dtest = xgb.DMatrix(X_clean)

        raw_tree = np.mean(
            [model.predict(dtest) for model in self.models], axis=0
        )
        raw_linear = self.ridge.predict(X_clean)

        n_assets = len(tickers)
        tree_df = pd.DataFrame(
            raw_tree.reshape(-1, n_assets), index=index, columns=tickers
        )
        linear_df = pd.DataFrame(
            raw_linear.reshape(-1, n_assets), index=index, columns=tickers
        )

        pred = (
            self.xgb_weight * self._row_normalize(tree_df)
            + (1.0 - self.xgb_weight) * self._row_normalize(linear_df)
        )

        # Causal smoothing and lagged baseline subtraction.
        fast = pred.ewm(span=self.ema1_span, min_periods=1).mean()
        smooth = fast.ewm(span=self.ema2_span, min_periods=1).mean()
        baseline = smooth.shift(1).ewm(
            span=self.slow_span, min_periods=1
        ).mean()
        signal = smooth.sub(baseline).fillna(0.0)

        centered = signal.sub(signal.mean(axis=1), axis=0).fillna(0.0)
        dispersion = centered.std(axis=1).replace(0.0, np.nan)
        z = centered.div(dispersion, axis=0).fillna(0.0).clip(-2.5, 2.5)
        desired = np.sign(z) * z.abs().pow(1.40)
        desired = desired.sub(desired.mean(axis=1), axis=0).fillna(0.0)

        # Gradual initialization and turnover hysteresis.
        values = desired.to_numpy(dtype=np.float64)
        n_rows, n_assets = values.shape
        ramp = np.minimum(
            np.arange(1, n_rows + 1, dtype=np.float64)
            / max(self.warmup_bars, 1),
            1.0,
        ).reshape(-1, 1)
        values *= ramp
        held = np.zeros_like(values)
        current = np.zeros(n_assets, dtype=np.float64)
        for t in range(n_rows):
            delta = values[t] - current
            step = np.sign(delta) * np.maximum(
                np.abs(delta) - self.trade_band, 0.0
            )
            current = current + step
            held[t] = current
            
        output = pd.DataFrame(
            held, index=index, columns=tickers, dtype=np.float64
        )
        return output.sub(output.mean(axis=1), axis=0).fillna(0.0)
