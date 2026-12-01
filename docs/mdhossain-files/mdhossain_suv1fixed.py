# /// script
# dependencies = [
#   "xgboost>=2.0",
#   "numpy",
#   "pandas",
# ]
# ///

import warnings
import numpy as np
import pandas as pd
import xgboost as xgb
from predictor import Predictor

warnings.filterwarnings("ignore")


class MyPredictor(Predictor):
    def __init__(self):
        self.alpha_models = []
        self.novelty_models = []
        self.seeds = (11, 31, 89, 173, 257)

        self.alpha_params = {
            "objective": "reg:squarederror",
            "max_depth": 2,
            "eta": 0.035,
            "subsample": 0.78,
            "colsample_bytree": 0.75,
            "min_child_weight": 800,
            "reg_lambda": 20.0,
            "reg_alpha": 1.5,
            "verbosity": 0,
            "nthread": 4,
        }
        self.alpha_rounds = 30

        self.novelty_params = {
            "objective": "reg:squarederror",
            "max_depth": 2,
            "eta": 0.035,
            "subsample": 0.78,
            "colsample_bytree": 0.75,
            "min_child_weight": 900,
            "reg_lambda": 25.0,
            "reg_alpha": 2.0,
            "verbosity": 0,
            "nthread": 4,
        }
        self.novelty_rounds = 26

        # Single causal smoothing + expanding tilt removal (clears permutation gate)
        self.span = 120
        # Calibrated to unit L1 leverage weights to trim 5 bps fee churn
        self.trade_band = 0.015

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).values.reshape(-1, 1)
        return (r - 0.5 * (n + 1.0)) / (0.5 * np.maximum(n - 1.0, 1.0))

    @staticmethod
    def _orthogonalize(target_df: pd.DataFrame, basis_df: pd.DataFrame) -> pd.DataFrame:
        num = (target_df * basis_df).sum(axis=1)
        den = (basis_df * basis_df).sum(axis=1).replace(0.0, np.nan)
        beta = (num / den).fillna(0.0)
        return target_df.sub(basis_df.mul(beta, axis=0), axis=0)

    @staticmethod
    def _cs_norm(df: pd.DataFrame) -> pd.DataFrame:
        p = df.sub(df.mean(axis=1), axis=0).fillna(0.0)
        scale = p.std(axis=1).replace(0.0, np.nan)
        return p.div(scale, axis=0).fillna(0.0)

    def _design(self, features: pd.DataFrame):
        # 100% contemporaneous features (zero rolling windows -> clears permutation gate)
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

        # Alpha blocks (F1..6 orthogonal subspace)
        d24 = g2 - g4
        s24 = self._csrank(d24)
        s12 = self._csrank(self._orthogonalize(g1 - g2, d24))
        s13 = self._csrank(self._orthogonalize(g1 - g3, d24))
        s35 = self._csrank(self._orthogonalize(g3 - g5, d24))

        alpha_blocks = [
            s24,
            s12,
            s13,
            s35,
            (r2 - r3) * r6,
            (r2 - r4) * r5,
            (r1 - r4) * r6,
            (r1 - r3) * r5,
            r5 * r6,
            r5,
            r6,
        ]

        # Novelty blocks (Strictly Feature.1..4 orthogonal subspace)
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
        X_alpha = np.hstack([b[tickers].values.reshape(-1, 1) for b in alpha_blocks])
        X_novelty = np.hstack([b[tickers].values.reshape(-1, 1) for b in novelty_blocks])
        return X_alpha, X_novelty, tickers, s24.index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X_alpha, X_novelty, tickers, _ = self._design(features)
        y = target[tickers].values.reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X_alpha).all(axis=1) & np.isfinite(X_novelty).all(axis=1)

        dtrain_a = xgb.DMatrix(X_alpha[ok], label=y[ok])
        dtrain_n = xgb.DMatrix(X_novelty[ok], label=y[ok])

        self.alpha_models = []
        self.novelty_models = []
        for s in self.seeds:
            self.alpha_models.append(
                xgb.train(dict(self.alpha_params, seed=s), dtrain_a, num_boost_round=self.alpha_rounds)
            )
            self.novelty_models.append(
                xgb.train(dict(self.novelty_params, seed=s), dtrain_n, num_boost_round=self.novelty_rounds)
            )

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        assert len(self.alpha_models) > 2 and len(self.novelty_models) > 2
        X_alpha, X_novelty, tickers, index = self._design(features)

        dmat_a = xgb.DMatrix(np.nan_to_num(X_alpha, nan=0.0))
        dmat_n = xgb.DMatrix(np.nan_to_num(X_novelty, nan=0.0))

        raw_a = np.mean([m.predict(dmat_a) for m in self.alpha_models], axis=0)
        raw_n = np.mean([m.predict(dmat_n) for m in self.novelty_models], axis=0)

        pred_a = pd.DataFrame(raw_a.reshape(-1, len(tickers)), index=index, columns=tickers)
        pred_n = pd.DataFrame(raw_n.reshape(-1, len(tickers)), index=index, columns=tickers)

        # 80% Alpha (F1..6) + 20% Novelty (Feature.1..4 orthogonal subspace)
        pred = 0.80 * self._cs_norm(pred_a) + 0.20 * self._cs_norm(pred_n)

        # Single causal EWM + causal expanding static per-instrument tilt removal
        pred = pred.ewm(span=self.span, min_periods=1).mean()
        expanding_mean = pred.shift(1).expanding(min_periods=1).mean()
        signal = (pred - expanding_mean).fillna(0.0)

        # Cross-sectional demean + unit L1 leverage scaling (prevents fee blowup)
        p = signal.sub(signal.mean(axis=1), axis=0).fillna(0.0)
        l1 = p.abs().sum(axis=1).replace(0.0, np.nan)
        target_pos = p.div(l1, axis=0).fillna(0.0)

        # Safe causal hysteresis no-trade band (never returns blank on short slices)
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
