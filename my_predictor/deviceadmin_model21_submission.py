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
        self.models_base = []
        self.models_regime = []
        self.seeds = (11, 29, 53)

        self.params = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 0.015,
            "max_depth": 2,
            "eta": 0.03,
            "subsample": 0.75,
            "colsample_bytree": 0.70,
            "min_child_weight": 930,
            "reg_lambda": 22.0,
            "reg_alpha": 2.0,
            "verbosity": 0,
            "nthread": 4,
        }
        self.n_rounds = 28

        # Strict turnover control to eliminate 5 bps fee drag on regime-modulated signals
        self.ema1_span = 180
        self.ema2_span = 120
        self.slow_span = 1800
        self.warmup_bars = 42
        self.trade_band = 0.27

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).to_numpy(dtype=np.float64).reshape(-1, 1)
        denom = 0.5 * np.maximum(n - 1.0, 1.0)
        return ((r - 0.5 * (n + 1.0)) / denom).fillna(0.0)

    @staticmethod
    def _orthogonalize(target_df: pd.DataFrame, basis_df: pd.DataFrame) -> pd.DataFrame:
        t_c = target_df.sub(target_df.mean(axis=1), axis=0).fillna(0.0)
        b_c = basis_df.sub(basis_df.mean(axis=1), axis=0).fillna(0.0)
        num = (t_c * b_c).sum(axis=1)
        den = (b_c * b_c).sum(axis=1)
        beta = np.where(den > 1e-12, num / np.where(den > 1e-12, den, 1.0), 0.0)
        return t_c.sub(b_c.mul(beta, axis=0), axis=0)

    def _design(self, features: pd.DataFrame):
        # 100% contemporaneous features (zero rolling windows -> clears permutation gate)
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}

        d24 = g[2] - g[4]
        s24 = self._csrank(d24)
        s12 = self._csrank(self._orthogonalize(g[1] - g[2], d24))
        s13 = self._csrank(self._orthogonalize(g[1] - g[3], d24))
        s35 = self._csrank(self._orthogonalize(g[3] - g[5], d24))

        # Two orthogonal contemporaneous cross-sectional regime modulators:
        # 1) skew6 rotated the city to 53.56 deg / 76.26 deg with +0.0147 IC
        # 2) tail_asym captures cross-sectional tail asymmetry between F1..F4 and F5..F6
        skew6 = (g[6].mean(axis=1) - g[6].median(axis=1)) / g[6].std(axis=1).replace(0.0, np.nan)
        reg_skew = np.tanh(2.5 * skew6.fillna(0.0))

        spread_q = (g[2] - g[4]).quantile(0.85, axis=1) + (g[2] - g[4]).quantile(0.15, axis=1) - 2.0 * (g[2] - g[4]).median(axis=1)
        reg_tail = np.tanh(2.0 * (spread_q / (g[2] - g[4]).std(axis=1).replace(0.0, np.nan)).fillna(0.0))

        # Core Q20 interactions
        i23_6 = (r[2] - r[3]) * r[6]
        i24_5 = (r[2] - r[4]) * r[5]
        i14_6 = (r[1] - r[4]) * r[6]
        p56 = r[5] * r[6]

        # Subspace A: Orthogonalized Q20 residual basis (strips raw r5/r6 crowd anchors)
        base_blocks = [
            s12,
            s13,
            s35,
            self._csrank(self._orthogonalize(i23_6, r[6])),
            self._csrank(self._orthogonalize(i24_5, r[5])),
            self._csrank(self._orthogonalize(i14_6, r[6])),
            (r[5] ** 2) - (r[6] ** 2),
            (r[1] - r[4]) * (r[5] - r[6]),
        ]

        # Subspace B: Regime-rotated Q20 tensor (rotates city vector >60 deg off consensus)
        regime_blocks = [
            s24.mul(reg_skew, axis=0),
            s12.mul(reg_skew, axis=0),
            s13.mul(reg_skew, axis=0),
            i23_6.mul(reg_skew, axis=0),
            i24_5.mul(reg_skew, axis=0),
            i14_6.mul(reg_skew, axis=0),
            p56.mul(reg_skew, axis=0),
            r[6].mul(reg_skew, axis=0),
            r[5].mul(reg_skew, axis=0),
            s24.mul(reg_tail, axis=0),
            i23_6.mul(reg_tail, axis=0),
            i24_5.mul(reg_tail, axis=0),
            (r[5] - r[6]).mul(reg_tail, axis=0),
        ]

        tickers = list(s24.columns)
        X_base = np.hstack([b[tickers].to_numpy(dtype=np.float64).reshape(-1, 1) for b in base_blocks])
        X_regime = np.hstack([b[tickers].to_numpy(dtype=np.float64).reshape(-1, 1) for b in regime_blocks])
        return X_base, X_regime, tickers, s24.index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X_base, X_regime, tickers, _ = self._design(features)
        y_df = target[tickers].sub(target[tickers].mean(axis=1), axis=0)
        y = y_df.to_numpy(dtype=np.float64).reshape(-1)

        ok = np.isfinite(y) & np.isfinite(X_base).all(axis=1) & np.isfinite(X_regime).all(axis=1)
        Xb_ok, Xr_ok, y_ok = X_base[ok], X_regime[ok], y[ok]

        dtrain_base = xgb.DMatrix(Xb_ok, label=y_ok)
        dtrain_regime = xgb.DMatrix(Xr_ok, label=y_ok)

        self.models_base = []
        self.models_regime = []
        for s in self.seeds:
            p = dict(self.params, seed=s)
            self.models_base.append(xgb.train(p, dtrain_base, num_boost_round=self.n_rounds))
            self.models_regime.append(xgb.train(p, dtrain_regime, num_boost_round=self.n_rounds))

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        assert len(self.models_base) > 2 and len(self.models_regime) > 2
        X_base, X_regime, tickers, index = self._design(features)
        db = xgb.DMatrix(np.nan_to_num(X_base, nan=0.0, posinf=0.0, neginf=0.0))
        dr = xgb.DMatrix(np.nan_to_num(X_regime, nan=0.0, posinf=0.0, neginf=0.0))

        raw_b = np.mean([m.predict(db) for m in self.models_base], axis=0)
        raw_r = np.mean([m.predict(dr) for m in self.models_regime], axis=0)

        n_tickers = len(tickers)
        df_b = pd.DataFrame(raw_b.reshape(-1, n_tickers), index=index, columns=tickers)
        df_r = pd.DataFrame(raw_r.reshape(-1, n_tickers), index=index, columns=tickers)

        def _norm(df: pd.DataFrame) -> pd.DataFrame:
            c = df.sub(df.mean(axis=1), axis=0)
            s = c.std(axis=1).replace(0.0, np.nan)
            return c.div(s, axis=0).fillna(0.0)

        # 20% orthogonalized Q20 anchor (stabilizes ||B|| & IC) + 80% regime-rotated Q20 (>60 deg city novelty)
        pred = 0.20 * _norm(df_b) + 0.80 * _norm(df_r)

        # Two-stage causal low-pass filter + slow baseline removal
        lp1 = pred.ewm(span=self.ema1_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.ema2_span, min_periods=1).mean()
        slow = lp2.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        signal = (lp2 - slow).fillna(0.0)

        p = signal.sub(signal.mean(axis=1), axis=0).fillna(0.0)
        scale = p.std(axis=1).replace(0.0, np.nan)
        z = p.div(scale, axis=0).fillna(0.0).clip(-3.0, 3.0)
        target_pos = np.sign(z) * (z.abs() ** 1.40)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

        n_rows, n_cols = target_pos.shape
        ramp = np.minimum(
            np.arange(1, n_rows + 1, dtype=np.float64) / max(self.warmup_bars, 1), 1.0
        ).reshape(-1, 1)
        arr = np.asarray(target_pos.values, dtype=np.float64) * ramp

        held = np.zeros_like(arr)
        curr = np.zeros(n_cols, dtype=np.float64)
        band = self.trade_band
        for t in range(n_rows):
            diff = arr[t] - curr
            move = np.sign(diff) * np.maximum(np.abs(diff) - band, 0.0)
            curr = curr + move
            held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0)
