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


class AmonRaS2V13Predictor(Predictor):
    def __init__(self):
        self.models = []
        self.seeds = (11, 42, 97, 173, 257)
        self.params = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 0.015,
            "max_depth": 2,
            "eta": 0.03,
            "subsample": 0.80,
            "colsample_bytree": 0.75,
            "min_child_weight": 900,
            "reg_lambda": 25.0,
            "reg_alpha": 2.0,
            "verbosity": 0,
            "nthread": 4,
        }
        self.n_rounds = 30

        # Calibrated multi-day smoothing + causal tilt removal + 5bp turnover deadzone
        self.smooth_span = 160
        self.second_span = 100
        self.tilt_span = 600
        self.tail_power = 1.38
        self.trade_band = 0.32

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
    def _get_feat(features: pd.DataFrame, name: str) -> pd.DataFrame:
        if isinstance(features.columns, pd.MultiIndex):
            for lvl in range(features.columns.nlevels):
                if name in features.columns.get_level_values(lvl):
                    return features.xs(name, level=lvl, axis=1)
        if name in features.columns:
            return features[name]
        cols = [c for c in features.columns if name in str(c)]
        return features[cols]

    def _blocks(self, features: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], pd.Series]:
        # Strictly Feature.1..4 orthogonal subspace from DanteVane_S2_V13 (60.79 deg City Novelty)
        g = {i: self._get_feat(features, f"Feature.{i}") for i in range(1, 5)}
        r = {i: self._csrank(g[i]) for i in range(1, 5)}

        cs_disp = (
            g[1].std(axis=1).fillna(0.0)
            + g[2].std(axis=1).fillna(0.0)
            + g[3].std(axis=1).fillna(0.0)
            + g[4].std(axis=1).fillna(0.0)
        ) / 4.0

        d10 = g[2] - g[1]
        s10 = self._csrank(d10)
        s20 = self._csrank(self._orthogonalize(g[3] - g[1], d10))
        s30 = self._csrank(self._orthogonalize(g[4] - g[1], d10))

        blocks = {
            "s10": s10,
            "s20": s20,
            "s30": s30,
            "i10_2": (r[2] - r[1]) * r[3],
            "i20_3": (r[3] - r[1]) * r[4],
            "i31_0": (r[4] - r[2]) * r[1],
            "p12": r[2] * r[3],
            "p14": r[1] * r[4],
            "r0": r[1],
            "r1": r[2],
        }
        return blocks, cs_disp

    def _design(self, features: pd.DataFrame):
        b, cs_disp = self._blocks(features)
        tickers = list(b["s10"].columns)
        X = np.hstack([d[tickers].values.reshape(-1, 1) for d in b.values()])
        return X, tickers, b["s10"].index, cs_disp

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _, _ = self._design(features)
        y = target[tickers].values.reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)

        dtrain = xgb.DMatrix(X[ok], label=y[ok])
        self.models = []
        for s in self.seeds:
            p = dict(self.params, seed=s)
            self.models.append(xgb.train(p, dtrain, num_boost_round=self.n_rounds))

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        assert len(self.models) > 0, "Must call train() before predict()"
        X, tickers, index, cs_disp = self._design(features)
        dtest = xgb.DMatrix(np.nan_to_num(X, nan=0.0))

        raw = np.mean([m.predict(dtest) for m in self.models], axis=0)
        pred = pd.DataFrame(raw.reshape(-1, len(tickers)), index=index, columns=tickers)

        # Two-stage causal smoothing + causal tilt removal
        lp1 = pred.ewm(span=self.smooth_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.second_span, min_periods=1).mean()
        tilt = lp2.shift(1).ewm(span=self.tilt_span, min_periods=1).mean()
        signal = (lp2 - tilt).fillna(0.0)

        # Cross-sectional standardization + causal dispersion gate
        p = signal.sub(signal.mean(axis=1), axis=0).fillna(0.0)
        scale = p.std(axis=1).replace(0.0, np.nan)
        z = p.div(scale, axis=0).fillna(0.0).clip(-3.0, 3.0)

        disp_ref = cs_disp.shift(1).expanding(min_periods=1).median().replace(0.0, np.nan)
        disp_gate = (cs_disp / disp_ref).fillna(1.0).clip(0.50, 1.65)

        target_pos = (np.sign(z) * (z.abs() ** self.tail_power)).mul(disp_gate, axis=0)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

        # Causal hysteresis deadzone (eliminates 5 bps fee drag on minor noise)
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
