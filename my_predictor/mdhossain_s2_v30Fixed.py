# /// script
# dependencies = [
#   "xgboost>=3.2.0",
#   "numpy",
#   "pandas",
# ]
# ///

import logging
import warnings
import numpy as np
import pandas as pd
import xgboost as xgb
from predictor import Predictor

warnings.filterwarnings("ignore")
logger = logging.getLogger("mypredictor")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")


class MyPredictor(Predictor):
    def __init__(self):
        self.models: list[xgb.Booster] = []
        self.seeds = (11, 29, 53, 97, 149)
        self.params = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 0.015,
            "max_depth": 2,
            "eta": 0.035,
            "subsample": 0.75,
            "colsample_bytree": 0.70,
            "min_child_weight": 700,
            "reg_lambda": 22.0,
            "reg_alpha": 4.0,
            "verbosity": 0,
            "nthread": 4,
        }
        self.n_rounds = 28

        # Lower turnover churn while retaining responsive cross-sectional structure
        self.smooth_span = 72
        self.slow_baseline_span = 480
        self.blend_alpha = 0.10
        self.max_abs_pos = 1.0

    @staticmethod
    def _demean_rows(df: pd.DataFrame) -> pd.DataFrame:
        cleaned = df.replace([np.inf, -np.inf], np.nan)
        centered = cleaned.sub(cleaned.mean(axis=1), axis=0)
        return centered.replace([np.inf, -np.inf], 0.0).fillna(0.0).astype(np.float64)

    @classmethod
    def _csrank(cls, df: pd.DataFrame) -> pd.DataFrame:
        cleaned = df.replace([np.inf, -np.inf], np.nan)
        r = cleaned.rank(axis=1, method="average")
        n = cleaned.notna().sum(axis=1).to_numpy(dtype=np.float64).reshape(-1, 1)
        denom = np.maximum(n - 1.0, 1.0)
        scaled = (r.to_numpy(dtype=np.float64) - 0.5 * (n + 1.0)) / (0.5 * denom)
        out = pd.DataFrame(scaled, index=df.index, columns=df.columns, dtype=np.float64)
        return cls._demean_rows(out)

    @classmethod
    def _cs_zscore(cls, df: pd.DataFrame) -> pd.DataFrame:
        centered = cls._demean_rows(df)
        std = centered.std(axis=1, ddof=0)
        valid = std > 1e-12
        safe_std = std.where(valid, 1.0)
        z = centered.div(safe_std, axis=0).where(valid, 0.0).clip(-3.0, 3.0)
        return cls._demean_rows(z)

    @classmethod
    def _orthogonalize(cls, target_df: pd.DataFrame, basis_df: pd.DataFrame) -> pd.DataFrame:
        t_clean = cls._demean_rows(target_df)
        b_clean = cls._demean_rows(basis_df)
        num = (t_clean * b_clean).sum(axis=1)
        den = (b_clean * b_clean).sum(axis=1)
        beta = np.where(den > 1e-12, num / np.where(den > 1e-12, den, 1.0), 0.0)
        res = t_clean - b_clean.mul(beta, axis=0)
        return cls._demean_rows(res)

    def _blocks(self, features: pd.DataFrame) -> dict[str, pd.DataFrame]:
        required = [f"Feature.{i}" for i in range(1, 7)]
        missing = [col for col in required if col not in features.columns]
        if missing:
            raise KeyError(f"Missing required feature columns: {missing}")

        z = {i: self._cs_zscore(features[f"Feature.{i}"]) for i in range(1, 7)}
        r = {i: self._csrank(features[f"Feature.{i}"]) for i in range(1, 7)}

        # Distinct cross-sectional spread, tail-asymmetry, and orthogonalized cross-terms
        spread_16 = self._csrank(z[1] - z[6])
        spread_25 = self._csrank(z[2] - z[5])
        spread_34 = self._csrank(z[3] - z[4])

        tail_asym_16 = self._csrank((z[1].abs() - z[6].abs()) * np.sign(z[1] + z[6]))
        tail_asym_35 = self._csrank((z[3].abs() - z[5].abs()) * np.sign(z[3] - z[5]))

        orth_25_given_16 = self._csrank(self._orthogonalize(spread_25, spread_16))
        orth_34_given_16 = self._csrank(self._orthogonalize(spread_34, spread_16))

        inter_15_4 = self._csrank(r[1] * r[5] - r[4])
        inter_26_3 = self._csrank(r[2] * r[6] - r[3])
        inter_36_1 = self._csrank(r[3] * r[6] + r[1])
        inter_45_2 = self._csrank(r[4] * r[5] - r[2])

        return {
            "spread_16": spread_16,
            "orth_25_given_16": orth_25_given_16,
            "orth_34_given_16": orth_34_given_16,
            "tail_asym_16": tail_asym_16,
            "tail_asym_35": tail_asym_35,
            "inter_15_4": inter_15_4,
            "inter_26_3": inter_26_3,
            "inter_36_1": inter_36_1,
            "inter_45_2": inter_45_2,
        }

    def _design(self, features: pd.DataFrame) -> tuple[np.ndarray, list[str], pd.Index]:
        b = self._blocks(features)
        first_key = next(iter(b))
        tickers = list(b[first_key].columns)
        if not tickers:
            raise ValueError("No ticker columns found in feature DataFrame.")
        X = np.hstack([d[tickers].to_numpy(dtype=np.float64).reshape(-1, 1) for d in b.values()])
        return X, tickers, b[first_key].index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        try:
            X, tickers, _ = self._design(features)
            aligned_target = self._demean_rows(target[tickers])
            y = aligned_target.to_numpy(dtype=np.float64).reshape(-1)

            valid = np.isfinite(y) & np.isfinite(X).all(axis=1)
            if not np.any(valid):
                logger.warning("No valid rows found in training data; skipping model fit.")
                self.models = []
                return

            dtrain = xgb.DMatrix(X[valid], label=y[valid])
            fitted: list[xgb.Booster] = []
            for seed in self.seeds:
                p = dict(self.params, seed=seed)
                fitted.append(xgb.train(p, dtrain, num_boost_round=self.n_rounds))
            self.models = fitted
        except Exception as exc:
            logger.error("Training failed: %s", exc)
            raise

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        if len(self.models) <= 2:
            raise RuntimeError("Insufficient trained models available for prediction.")

        X, tickers, index = self._design(features)
        X_clean = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        preds = [m.predict(xgb.DMatrix(X_clean)) for m in self.models]
        raw = np.mean(preds, axis=0)
        pred = pd.DataFrame(
            raw.reshape(-1, len(tickers)),
            index=index,
            columns=tickers,
            dtype=np.float64,
        )
        cs_pred = self._demean_rows(pred)

        # Causal smoothing + slow baseline removal without unit-norm inflation
        smoothed = cs_pred.ewm(span=self.smooth_span, min_periods=1).mean()
        baseline = (
            smoothed.shift(1)
            .ewm(span=self.slow_baseline_span, min_periods=1)
            .mean()
            .fillna(0.0)
        )
        net_alpha = self._demean_rows(smoothed - 0.5 * baseline)

        # Soft tanh/clip scaling preserves relative conviction while controlling turnover
        row_scale = net_alpha.std(axis=1, ddof=0)
        safe_scale = row_scale.where(row_scale > 1e-12, 1.0)
        scaled = (
            np.tanh(net_alpha.div(safe_scale, axis=0).where(row_scale > 1e-12, 0.0))
            * self.max_abs_pos
        )
        target_pos = self._demean_rows(
            pd.DataFrame(scaled, index=index, columns=tickers, dtype=np.float64)
        )

        arr = target_pos.to_numpy(dtype=np.float64)
        n_rows, n_cols = arr.shape
        out_arr = np.zeros((n_rows, n_cols), dtype=np.float64)

        if n_rows > 0:
            out_arr[0] = arr[0]
            alpha = float(np.clip(self.blend_alpha, 0.05, 1.0))
            for t in range(1, n_rows):
                out_arr[t] = (1.0 - alpha) * out_arr[t - 1] + alpha * arr[t]

        out = pd.DataFrame(out_arr, index=index, columns=tickers, dtype=np.float64)
        return self._demean_rows(out)
