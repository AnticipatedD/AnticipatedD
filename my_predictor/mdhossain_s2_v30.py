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
            "subsample": 0.78,
            "colsample_bytree": 0.75,
            "min_child_weight": 600,
            "reg_lambda": 25.0,
            "reg_alpha": 3.0,
            "verbosity": 0,
            "nthread": 4,
        }
        self.n_rounds = 35

        # Lighter causal smoothing to reduce phase lag while damping high-frequency noise
        self.fast_ema_span = 24
        self.slow_baseline_span = 360
        self.blend_alpha = 0.35
        self.max_abs_pos = 1.0

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).values.reshape(-1, 1)
        denom = np.maximum(n - 1.0, 1.0)
        out = (r - 0.5 * (n + 1.0)) / (0.5 * denom)
        return out.replace([np.inf, -np.inf], 0.0).fillna(0.0)

    @staticmethod
    def _demean_rows(df: pd.DataFrame) -> pd.DataFrame:
        centered = df.sub(df.mean(axis=1), axis=0)
        return centered.replace([np.inf, -np.inf], 0.0).fillna(0.0)

    @staticmethod
    def _orthogonalize(target_df: pd.DataFrame, basis_df: pd.DataFrame) -> pd.DataFrame:
        t_clean = target_df.fillna(0.0)
        b_clean = basis_df.fillna(0.0)
        num = (t_clean * b_clean).sum(axis=1)
        den = (b_clean * b_clean).sum(axis=1)
        beta = np.where(den > 1e-12, num / den, 0.0)
        res = t_clean.sub(b_clean.mul(beta, axis=0), axis=0)
        return res.replace([np.inf, -np.inf], 0.0).fillna(0.0)

    def _blocks(self, features: pd.DataFrame) -> dict[str, pd.DataFrame]:
        required = [f"Feature.{i}" for i in range(1, 7)]
        missing = [col for col in required if col not in features.columns]
        if missing:
            raise KeyError(f"Missing required feature columns: {missing}")

        g1 = features["Feature.1"].astype(np.float64)
        g2 = features["Feature.2"].astype(np.float64)
        g3 = features["Feature.3"].astype(np.float64)
        g4 = features["Feature.4"].astype(np.float64)
        g5 = features["Feature.5"].astype(np.float64)
        g6 = features["Feature.6"].astype(np.float64)

        r1 = self._csrank(g1)
        r2 = self._csrank(g2)
        r3 = self._csrank(g3)
        r4 = self._csrank(g4)
        r5 = self._csrank(g5)
        r6 = self._csrank(g6)

        d24 = g2 - g4
        s24 = self._csrank(d24)
        s12 = self._csrank(self._orthogonalize(g1 - g2, d24))
        s13 = self._csrank(self._orthogonalize(g1 - g3, d24))
        s35 = self._csrank(self._orthogonalize(g3 - g5, d24))

        return {
            "s24": s24,
            "s12": s12,
            "s13": s13,
            "s35": s35,
            "i23_6": self._csrank((r2 - r3) * r6),
            "i24_5": self._csrank((r2 - r4) * r5),
            "i14_6": self._csrank((r1 - r4) * r6),
            "i13_5": self._csrank((r1 - r3) * r5),
            "p56": self._csrank(r5 * r6),
            "r5": r5,
            "r6": r6,
        }

    def _design(self, features: pd.DataFrame) -> tuple[np.ndarray, list[str], pd.Index]:
        b = self._blocks(features)
        tickers = list(b["s24"].columns)
        if not tickers:
            raise ValueError("No ticker columns found in feature DataFrame.")
        X = np.hstack([d[tickers].to_numpy(dtype=np.float64).reshape(-1, 1) for d in b.values()])
        return X, tickers, b["s24"].index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        try:
            X, tickers, _ = self._design(features)
            aligned_target = self._demean_rows(target[tickers].astype(np.float64))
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
        dtest = xgb.DMatrix(np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0))

        preds = [m.predict(dtest) for m in self.models]
        raw = np.mean(preds, axis=0)
        pred = pd.DataFrame(raw.reshape(-1, len(tickers)), index=index, columns=tickers, dtype=np.float64)

        # Cross-sectional centering + mild smoothing + slow drift removal
        cs_pred = self._demean_rows(pred)
        smoothed = cs_pred.ewm(span=self.fast_ema_span, min_periods=1).mean()
        baseline = smoothed.shift(1).ewm(span=self.slow_baseline_span, min_periods=1).mean().fillna(0.0)
        net_alpha = self._demean_rows(smoothed - 0.5 * baseline)

        # Unit L2 cross-sectional exposure per row with smooth temporal blending
        l2_norm = np.sqrt((net_alpha * net_alpha).sum(axis=1)).replace(0.0, np.nan)
        target_pos = net_alpha.div(l2_norm, axis=0).fillna(0.0)
        target_pos = self._demean_rows(target_pos.clip(-self.max_abs_pos, self.max_abs_pos))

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
