import warnings
import numpy as np
import pandas as pd
import xgboost as xgb
from predictor import Predictor

warnings.filterwarnings("ignore")


class MyPredictor(Predictor):
    def __init__(self):
        self.models = []
        self.seeds = (821, 1693, 2909)
        self.params = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 0.015,
            "max_depth": 2,
            "eta": 0.032,
            "subsample": 0.78,
            "colsample_bytree": 0.72,
            "min_child_weight": 950,
            "reg_lambda": 25.0,
            "reg_alpha": 2.5,
            "verbosity": 0,
            "nthread": 4,
        }
        self.n_rounds = 30
        self.ema1_span = 180
        self.ema2_span = 120
        self.slow_span = 1800
        self.trade_band = 0.24

    @staticmethod
    def _demean(df: pd.DataFrame) -> pd.DataFrame:
        return df.sub(df.mean(axis=1), axis=0).fillna(0.0)

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).to_numpy(dtype=np.float64).reshape(-1, 1)
        denom = 0.5 * np.maximum(n - 1.0, 1.0)
        return ((r - 0.5 * (n + 1.0)) / denom).fillna(0.0)

    @staticmethod
    def _proj_out(target_df: pd.DataFrame, unit_basis_df: pd.DataFrame) -> pd.DataFrame:
        t_c = target_df.sub(target_df.mean(axis=1), axis=0).fillna(0.0)
        dot = (t_c * unit_basis_df).sum(axis=1)
        return t_c.sub(unit_basis_df.mul(dot, axis=0), axis=0)

    def _orthonormal_basis(self, raw_bases: list[pd.DataFrame]) -> list[pd.DataFrame]:
        ortho_units = []
        for b in raw_bases:
            v = self._demean(b)
            for u in ortho_units:
                v = self._proj_out(v, u)
            norm = np.sqrt((v * v).sum(axis=1))
            safe_norm = norm.where(norm > 1e-12, 1.0)
            u_new = v.div(safe_norm, axis=0).where(norm > 1e-12, 0.0)
            ortho_units.append(u_new)
        return ortho_units

    def _strip_subspace(self, df: pd.DataFrame, ortho_units: list[pd.DataFrame]) -> pd.DataFrame:
        out = self._demean(df)
        for u in ortho_units:
            out = self._proj_out(out, u)
        return self._demean(out)

    def _design(self, features: pd.DataFrame):
        f1 = features["Feature.1"]
        f2 = features["Feature.2"]
        f3 = features["Feature.3"]
        f4 = features["Feature.4"]
        f5 = features["Feature.5"]
        f6 = features["Feature.6"]

        r1 = self._csrank(f1)
        r2 = self._csrank(f2)
        r3 = self._csrank(f3)
        r4 = self._csrank(f4)
        r5 = self._csrank(f5)
        r6 = self._csrank(f6)

        s24 = self._csrank(f2 - f4)
        tickers = sorted(s24.columns, key=lambda c: int(c.split(".")[-1]))

        raw_pot = [
            r5[tickers],
            r6[tickers],
            s24[tickers],
            ((r2 - r4) * r5)[tickers],
            ((r2 - r3) * r6)[tickers],
        ]
        ortho_units = self._orthonormal_basis(raw_pot)

        def _orth_rank(expr: pd.DataFrame) -> pd.DataFrame:
            return self._csrank(self._strip_subspace(expr[tickers], ortho_units))

        blocks = [
            _orth_rank(f1 - f2),
            _orth_rank(f1 - f3),
            _orth_rank(f3 - f5),
            _orth_rank(f1 - f4),
            _orth_rank(f2 - f5),
            _orth_rank(f4 - f6),
            _orth_rank((r1 - r4) * r6),
            _orth_rank((r1 - r3) * r5),
            _orth_rank((r3 - r4) * r6),
            _orth_rank((r1 - r2) * r3),
            _orth_rank((r3 - r5) * r1),
            _orth_rank(r1 * r4),
            _orth_rank(r3 * r5),
        ]

        X = np.hstack([blk[tickers].values.reshape(-1, 1) for blk in blocks])
        return X, ortho_units, tickers, s24.index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, ortho_units, tickers, _ = self._design(features)
        y_orth = self._strip_subspace(target[tickers], ortho_units)
        y = y_orth.to_numpy(dtype=np.float64).reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        dtrain = xgb.DMatrix(X[ok], label=y[ok])
        self.models = [
            xgb.train(dict(self.params, seed=s), dtrain, num_boost_round=self.n_rounds)
            for s in self.seeds
        ]

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, ortho_units, tickers, index = self._design(features)
        dtest = xgb.DMatrix(np.nan_to_num(X, nan=0.0))

        raw = np.mean([m.predict(dtest) for m in self.models], axis=0)
        pred = self._demean(
            pd.DataFrame(raw.reshape(-1, len(tickers)), index=index, columns=tickers)
        )
        pred = self._strip_subspace(pred, ortho_units)

        lp1 = pred.ewm(span=self.ema1_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.ema2_span, min_periods=1).mean()
        slow = lp2.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        signal = self._demean(lp2 - slow)

        scale = signal.std(axis=1).replace(0.0, np.nan)
        z = signal.div(scale, axis=0).fillna(0.0).clip(-2.2, 2.2)
        demeaned_signal = self._demean(z)

        arr = np.asarray(demeaned_signal.values, dtype=np.float64)
        n_rows = arr.shape[0]
        held = arr.copy()
        if n_rows > 1:
            curr = arr[0].copy()
            for t in range(1, n_rows):
                diff = arr[t] - curr
                curr = curr + np.sign(diff) * np.maximum(np.abs(diff) - self.trade_band, 0.0)
                held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)
        return self._demean(out)
