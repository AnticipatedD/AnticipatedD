# /// script
# dependencies = [
#   "lightgbm>=4.0",
#   "xgboost>=2.0",
#   "numpy",
#   "pandas",
# ]
# ///

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from predictor import Predictor

warnings.filterwarnings("ignore")


class MyPredictor(Predictor):
    def __init__(self):
        self.lgb_alpha_models = []
        self.xgb_alpha_models = []
        self.xgb_novelty_models = []
        self.seeds = (23, 41, 103, 199)

        self.lgb_params = {
            "objective": "huber",
            "alpha": 0.020,
            "boosting_type": "gbdt",
            "extra_trees": False,
            "num_leaves": 5,
            "max_depth": 2,
            "learning_rate": 0.03,
            "subsample": 0.75,
            "subsample_freq": 1,
            "colsample_bytree": 0.72,
            "min_child_samples": 950,
            "reg_alpha": 2.0,
            "reg_lambda": 22.0,
            "n_estimators": 42,
            "n_jobs": 4,
            "verbose": -1,
        }

        self.xgb_alpha_params = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 0.015,
            "max_depth": 2,
            "eta": 0.035,
            "subsample": 0.78,
            "colsample_bytree": 0.75,
            "min_child_weight": 850,
            "reg_lambda": 20.0,
            "reg_alpha": 2.0,
            "verbosity": 0,
            "nthread": 4,
        }
        self.xgb_alpha_rounds = 29

        self.xgb_novelty_params = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 0.015,
            "max_depth": 2,
            "eta": 0.015,
            "subsample": 0.80,
            "colsample_bytree": 0.80,
            "min_child_weight": 912,
            "reg_lambda": 10.0,
            "reg_alpha": 1.0,
            "verbosity": 0,
            "nthread": 4,
        }
        self.xgb_novelty_rounds = 26

        self.ema1_span = 195
        self.ema2_span = 130
        self.slow_span = 1800
        self.trade_band = 0.25

    @staticmethod
    def _robust_tanh(df: pd.DataFrame) -> pd.DataFrame:
        median = df.median(axis=1)
        mad = df.sub(median, axis=0).abs().median(axis=1).replace(0.0, np.nan)
        z = df.sub(median, axis=0).div(1.4826 * mad, axis=0).fillna(0.0)
        return np.tanh(0.70 * z)

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        ranks = df.rank(axis=1, method="average")
        counts = df.notna().sum(axis=1).to_numpy().reshape(-1, 1)
        denominator = 0.5 * np.maximum(counts - 1.0, 1.0)
        return (ranks - 0.5 * (counts + 1.0)) / denominator

    @staticmethod
    def _orthogonalize(
        target_df: pd.DataFrame, basis_df: pd.DataFrame
    ) -> pd.DataFrame:
        numerator = (target_df * basis_df).sum(axis=1)
        denominator = (basis_df * basis_df).sum(axis=1).replace(0.0, np.nan)
        beta = (numerator / denominator).fillna(0.0)
        return target_df.sub(basis_df.mul(beta, axis=0), axis=0)

    @staticmethod
    def _cs_norm(df: pd.DataFrame) -> pd.DataFrame:
        centered = df.sub(df.mean(axis=1), axis=0).fillna(0.0)
        scale = centered.std(axis=1).replace(0.0, np.nan)
        return centered.div(scale, axis=0).fillna(0.0)

    def _design(self, features: pd.DataFrame):
        required = [f"Feature.{i}" for i in range(1, 7)]
        missing = [name for name in required if name not in features.columns.get_level_values(0)]
        if missing:
            raise ValueError(f"Missing required feature columns: {missing}")

        g1, g2, g3, g4, g5, g6 = (
            features[name] for name in required
        )

        t1, t2, t3, t4, t5, t6 = (
            self._robust_tanh(group)
            for group in (g1, g2, g3, g4, g5, g6)
        )
        r1, r2, r3, r4, r5, r6 = (
            self._csrank(group)
            for group in (g1, g2, g3, g4, g5, g6)
        )

        d24 = g2 - g4
        s24 = self._csrank(d24)
        s12 = self._csrank(self._orthogonalize(g1 - g2, d24))
        s13 = self._csrank(self._orthogonalize(g1 - g3, d24))
        s35 = self._csrank(self._orthogonalize(g3 - g5, d24))

        energy = (t2.abs() + t5.abs() + t6.abs()) / 3.0
        rat_15 = self._csrank((t1 - t5) / (0.5 + energy))
        rat_63 = self._csrank((t6 - t3) / (0.5 + energy))
        rat_54 = self._csrank((t5 - t4) / (0.5 + energy))

        geom_156 = np.sign(t1 - t5) * np.sqrt((t1 - t5).abs() * r6.abs())
        geom_634 = np.sign(t6 - t3) * np.sqrt((t6 - t3).abs() * r4.abs())

        alpha_blocks = [
            s24,
            s12,
            s13,
            s35,
            rat_15,
            rat_63,
            rat_54,
            geom_156,
            geom_634,
            (r2 - r3) * r6,
            (r2 - r4) * r5,
            (r1 - r3) * r5,
            t1 * t6,
            r5 * r6,
            t6,
        ]

        d21 = g2 - g1
        s21 = self._csrank(d21)
        s31 = self._csrank(self._orthogonalize(g3 - g1, d21))
        s41 = self._csrank(self._orthogonalize(g4 - g1, d21))

        novelty_blocks = [
            s21,
            s31,
            s41,
            (r2 - r1) * r3,
            (r3 - r1) * r4,
            (r4 - r2) * r1,
            r2 * r3,
            r1 * r4,
            r1,
            r2,
        ]

        tickers = list(s24.columns)
        X_alpha = np.column_stack(
            [block[tickers].to_numpy().reshape(-1) for block in alpha_blocks]
        )
        X_novelty = np.column_stack(
            [block[tickers].to_numpy().reshape(-1) for block in novelty_blocks]
        )

        return X_alpha, X_novelty, tickers, s24.index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X_alpha, X_novelty, tickers, _ = self._design(features)
        y = target[tickers].to_numpy().reshape(-1)

        valid = (
            np.isfinite(y)
            & np.isfinite(X_alpha).all(axis=1)
            & np.isfinite(X_novelty).all(axis=1)
        )
        if not valid.any():
            raise ValueError("No finite training rows are available.")

        Xa_train = X_alpha[valid]
        Xn_train = X_novelty[valid]
        y_train = y[valid]

        dtrain_alpha = xgb.DMatrix(Xa_train, label=y_train)
        dtrain_novelty = xgb.DMatrix(Xn_train, label=y_train)

        self.lgb_alpha_models = []
        self.xgb_alpha_models = []
        self.xgb_novelty_models = []

        for seed in self.seeds:
            lgb_model = lgb.LGBMRegressor(
                **dict(self.lgb_params, random_state=seed)
            )
            lgb_model.fit(Xa_train, y_train)
            self.lgb_alpha_models.append(lgb_model)

            self.xgb_alpha_models.append(
                xgb.train(
                    dict(self.xgb_alpha_params, seed=seed),
                    dtrain_alpha,
                    num_boost_round=self.xgb_alpha_rounds,
                )
            )
            self.xgb_novelty_models.append(
                xgb.train(
                    dict(self.xgb_novelty_params, seed=seed),
                    dtrain_novelty,
                    num_boost_round=self.xgb_novelty_rounds,
                )
            )

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        if not self.lgb_alpha_models or not self.xgb_alpha_models or not self.xgb_novelty_models:
            raise ValueError("Call train() before predict().")

        X_alpha, X_novelty, tickers, index = self._design(features)
        X_alpha = np.nan_to_num(
            X_alpha, nan=0.0, posinf=0.0, neginf=0.0
        )
        X_novelty = np.nan_to_num(
            X_novelty, nan=0.0, posinf=0.0, neginf=0.0
        )

        n_tickers = len(tickers)
        if n_tickers == 0 or X_alpha.shape[0] != len(index) * n_tickers:
            raise ValueError("Feature dimensions do not match the prediction index.")

        dmatrix_alpha = xgb.DMatrix(X_alpha)
        dmatrix_novelty = xgb.DMatrix(X_novelty)

        raw_lgb = np.mean(
            [model.predict(X_alpha) for model in self.lgb_alpha_models],
            axis=0,
        )
        raw_xgb_alpha = np.mean(
            [model.predict(dmatrix_alpha) for model in self.xgb_alpha_models],
            axis=0,
        )
        raw_xgb_novelty = np.mean(
            [model.predict(dmatrix_novelty) for model in self.xgb_novelty_models],
            axis=0,
        )

        expected_size = len(index) * n_tickers
        if any(
            prediction.size != expected_size
            for prediction in (raw_lgb, raw_xgb_alpha, raw_xgb_novelty)
        ):
            raise ValueError("Model prediction dimensions do not match the input.")

        pred_alpha = pd.DataFrame(
            (0.50 * raw_lgb + 0.50 * raw_xgb_alpha).reshape(
                len(index), n_tickers
            ),
            index=index,
            columns=tickers,
        )
        pred_novelty = pd.DataFrame(
            raw_xgb_novelty.reshape(len(index), n_tickers),
            index=index,
            columns=tickers,
        )

        pred = 0.52 * self._cs_norm(pred_alpha) + 0.48 * self._cs_norm(
            pred_novelty
        )

        low_pass_1 = pred.ewm(span=self.ema1_span, min_periods=1).mean()
        low_pass_2 = low_pass_1.ewm(span=self.ema2_span, min_periods=1).mean()
        slow = low_pass_2.shift(1).ewm(
            span=self.slow_span, min_periods=1
        ).mean()
        signal = (low_pass_2 - slow).fillna(0.0)

        target_pos = self._cs_norm(signal).clip(-2.1, 2.1)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

        values = target_pos.to_numpy(dtype=np.float64)
        n_rows, n_columns = values.shape
        held = values.copy()

        if n_rows > 1:
            # Keep only the previous row's state; curr must be 1-D.
            curr = values[0].copy()
            for row in range(1, n_rows):
                diff = values[row] - curr
                move = np.sign(diff) * np.maximum(
                    np.abs(diff) - self.trade_band, 0.0
                )
                curr = curr + move
                held[row] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0).astype(np.float64)
