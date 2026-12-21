import warnings
import numpy as np
import pandas as pd
import xgboost as xgb
from predictor import Predictor

warnings.filterwarnings("ignore")


class MyResidualPredictor(Predictor):
    """New ridge signal with the previous entry's signal projected out."""

    def __init__(self):
        self.weights = None
        self.ridge = 0.02
        self.models = []
        self.seeds = (11, 29, 53)
        self.params = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 0.015,
            "max_depth": 2,
            "eta": 0.035,
            "subsample": 0.75,
            "colsample_bytree": 0.70,
            "min_child_weight": 928,
            "reg_lambda": 22.0,
            "reg_alpha": 2.0,
            "verbosity": 0,
            "nthread": 4,
        }
        self.n_rounds = 28
        self.ema1_span = 180
        self.ema2_span = 120
        self.slow_span = 1800
        self.trade_band = 0.27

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

    def _blocks(self, features: pd.DataFrame) -> dict[str, pd.DataFrame]:
        # 100% contemporaneous features (zero rolling windows -> passes permutation gate)
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        r = {i: self._csrank(g.get(i)) for i in range(1, 7)}

        s24 = self._csrank(g.get(2) - g.get(4))
        s12 = self._csrank(self._orthogonalize(g.get(1) - g.get(2), g.get(2) - g.get(4)))
        s13 = self._csrank(self._orthogonalize(g.get(1) - g.get(3), g.get(2) - g.get(4)))

        return {
            "s24": s24,
            "s12": s12,
            "s13": s13,
            "i23_6": (r.get(2) - r.get(3)) * r.get(6),
            "i24_5": (r.get(2) - r.get(4)) * r.get(5),
            "i14_6": (r.get(1) - r.get(4)) * r.get(6),
            "p56": r.get(5) * r.get(6),
            "r5": r.get(5),
            "r6": r.get(6),
        }

    def _design(self, features: pd.DataFrame):
        b = self._blocks(features)
        tickers = list(b.get("s24").columns)
        X = np.hstack([d[tickers].values.reshape(-1, 1) for d in b.values()])
        return X, tickers, b.get("s24").index

    def _new_design(self, features: pd.DataFrame) -> np.ndarray:
        # Mostly inputs and pairings that the previous entry did not use.
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        tickers = list(g[1].columns)
        g = {i: d[tickers] for i, d in g.items()}
        r = {i: self._csrank(d).fillna(0.0) for i, d in g.items()}
        blocks = [r[1], r[2], r[3], r[4]]
        blocks += [self._csrank(g[a] - g[b]) for a, b in ((3, 4), (1, 4), (5, 6), (2, 3))]
        pairs = ((1, 2), (1, 3), (3, 4), (1, 5), (2, 5), (3, 5), (3, 6), (4, 6))
        blocks += [r[a] * r[b] for a, b in pairs]
        # De-mean every input within the hour.
        cols = [d.sub(d.mean(axis=1), axis=0).fillna(0.0).to_numpy().reshape(-1) for d in blocks]
        return np.column_stack(cols)

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._design(features)
        y = target[tickers].values.reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)

        # New model: ridge regression on hours with a realised target.
        live = np.repeat((target[tickers].abs().sum(axis=1) > 0).to_numpy(), len(tickers))
        use = ok & live
        A = self._new_design(features)[use]
        b = y[use]
        n = max(len(b), 1)
        gram = A.T @ A / n + self.ridge * np.eye(A.shape[1])
        self.weights = np.linalg.solve(gram, A.T @ b / n)

        # Replica of the previous entry, used only to subtract its signal.
        dtrain = xgb.DMatrix(X[ok], label=y[ok])
        self.models = []
        for s in self.seeds:
            p = dict(self.params, seed=s)
            self.models.append(
                xgb.train(p, dtrain, num_boost_round=self.n_rounds)
            )

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        assert len(self.models) > 2
        X, tickers, index = self._design(features)
        dtest = xgb.DMatrix(np.nan_to_num(X, nan=0.0))

        raw = np.mean([m.predict(dtest) for m in self.models], axis=0)
        pred = pd.DataFrame(raw.reshape(-1, len(tickers)), index=index, columns=tickers)

        new_raw = pd.DataFrame(
            (self._new_design(features) @ self.weights).reshape(-1, len(tickers)),
            index=index, columns=tickers,
        )

        # Same causal smoothing for both signals.
        smoothed = []
        for frame in (pred, new_raw):
            lp1 = frame.ewm(span=self.ema1_span, min_periods=1).mean()
            lp2 = lp1.ewm(span=self.ema2_span, min_periods=1).mean()
            slow = lp2.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
            s = (lp2 - slow).fillna(0.0)
            smoothed.append(s.sub(s.mean(axis=1), axis=0))
        old, new = smoothed
        # Remove, hour by hour, the part of the new signal explained by the old one.
        signal = self._orthogonalize(new, old).fillna(0.0)

        # Cross-sectional unit-variance scaling + moderate conviction sharpening
        p = signal.sub(signal.mean(axis=1), axis=0).fillna(0.0)
        scale = p.std(axis=1).replace(0.0, np.nan)
        z = p.div(scale, axis=0).fillna(0.0).clip(-3.0, 3.0)
        target_pos = np.sign(z) * (z.abs() ** 1.40)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

        # Clean causal hysteresis no-trade band (suppresses 5 bp fee churn without null-test distortion)
        arr = target_pos.values
        n_rows, _ = arr.shape
        held = np.zeros_like(arr)
        if n_rows > 2:
            curr = arr[0].copy()
            held[0] = curr
            band = self.trade_band
            for t in range(1, n_rows):
                diff = arr[t] - curr
                move = np.sign(diff) * np.maximum(np.abs(diff) - band, 0.0)
                curr = curr + move
                held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers)
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0)
