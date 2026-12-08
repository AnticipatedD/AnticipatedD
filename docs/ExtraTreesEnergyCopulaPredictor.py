import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from predictor import Predictor

warnings.filterwarnings("ignore")

class ExtraTreesEnergyCopulaPredictor(Predictor):
    def __init__(self):
        self.et_models = []
        self.hgb_models = []
        self.seeds = (31, 89, 167)

        self.et_params = {
            "n_estimators": 90,
            "max_depth": 4,
            "min_samples_leaf": 750,
            "max_features": 0.65,
            "bootstrap": True,
            "max_samples": 0.75,
            "n_jobs": 4,
        }

        self.hgb_params = {
            "loss": "squared_error",
            "max_iter": 40,
            "max_leaf_nodes": 5,
            "max_depth": 2,
            "learning_rate": 0.03,
            "min_samples_leaf": 900,
            "l2_regularization": 20.0,
            "max_bins": 128,
        }

        self.ema1_span = 260
        self.ema2_span = 180
        self.slow_span = 2400
        self.track_rate = 0.018
        self.deadband = 0.06

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).to_numpy(dtype=np.float64).reshape(-1, 1)
        denom = 0.5 * np.maximum(n - 1.0, 1.0)
        return ((r - 0.5 * (n + 1.0)) / denom).fillna(0.0)

    @staticmethod
    def _robust_tanh(df: pd.DataFrame) -> pd.DataFrame:
        med = df.median(axis=1)
        mad = (df.sub(med, axis=0)).abs().median(axis=1)
        scale = 1.4826 * mad
        safe_scale = scale.where(scale > 1e-12, 1.0)
        z = df.sub(med, axis=0).div(safe_scale, axis=0).where(scale > 1e-12, 0.0)
        return np.tanh(0.68 * z).fillna(0.0)

    def _design(self, features: pd.DataFrame):
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}
        t = {i: self._robust_tanh(g[i]) for i in range(1, 7)}

        # Cross-sectional MAD energy denominator across all 6 features
        energy = sum(t[i].abs() for i in range(1, 7)) / 6.0

        rat_15 = self._csrank((t[1] - t[5]) / (0.45 + energy))
        rat_63 = self._csrank((t[6] - t[3]) / (0.45 + energy))
        rat_54 = self._csrank((t[5] - t[4]) / (0.45 + energy))
        rat_26 = self._csrank((t[2] - t[6]) / (0.45 + energy))

        # Signed geometric mean interactions
        geom_156 = np.sign(t[1] - t[5]) * np.sqrt((t[1] - t[5]).abs() * r[6].abs())
        geom_634 = np.sign(t[6] - t[3]) * np.sqrt((t[6] - t[3]).abs() * r[4].abs())
        geom_265 = np.sign(t[2] - t[6]) * np.sqrt((t[2] - t[6]).abs() * r[5].abs())

        blocks = [
            rat_15,
            rat_63,
            rat_54,
            rat_26,
            geom_156,
            geom_634,
            geom_265,
            t[1] * t[6],
            t[3] * t[5],
            t[4] * t[6],
            r[5],
            r[6],
        ]

        tickers = list(r[1].columns)
        X = np.hstack(
            [b[tickers].to_numpy(dtype=np.float64).reshape(-1, 1) for b in blocks]
        )
        return X, tickers, r[1].index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._design(features)
        y = target[tickers].clip(-3.5, 3.5).to_numpy(dtype=np.float64).reshape(-1)

        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        if np.sum(ok) < 500:
            self.et_models = []
            self.hgb_models = []
            return

        X_tr = np.asarray(X[ok], dtype=np.float64)
        y_tr = np.asarray(y[ok], dtype=np.float64)

        self.et_models = []
        self.hgb_models = []

        for s in self.seeds:
            et = ExtraTreesRegressor(**dict(self.et_params, random_state=s))
            et.fit(X_tr, y_tr)
            self.et_models.append(et)

            hgb = HistGradientBoostingRegressor(**dict(self.hgb_params, random_state=s))
            hgb.fit(X_tr, y_tr)
            self.hgb_models.append(hgb)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, tickers, index = self._design(features)
        if not self.et_models or not self.hgb_models:
            return pd.DataFrame(0.0, index=index, columns=tickers, dtype=np.float64)

        X_clean = np.asarray(np.nan_to_num(X, nan=0.0), dtype=np.float64)

        p_et = np.mean([m.predict(X_clean) for m in self.et_models], axis=0)
        p_hgb = np.mean([m.predict(X_clean) for m in self.hgb_models], axis=0)
        raw = 0.55 * p_et + 0.45 * p_hgb

        pred = pd.DataFrame(raw.reshape(-1, len(tickers)), index=index, columns=tickers)
        pred = pred.sub(pred.mean(axis=1), axis=0).fillna(0.0)

        lp1 = pred.ewm(span=self.ema1_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.ema2_span, min_periods=1).mean()
        tilt = lp2.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        sig = (lp2 - tilt).fillna(0.0)

        p = sig.sub(sig.mean(axis=1), axis=0).fillna(0.0)
        sd = p.std(axis=1)
        safe_sd = sd.where(sd > 1e-12, 1.0)
        z = p.div(safe_sd, axis=0).where(sd > 1e-12, 0.0).clip(-3.0, 3.0)
        desired = np.tanh(0.95 * z)
        desired = desired.sub(desired.mean(axis=1), axis=0).fillna(0.0)

        arr = desired.to_numpy(dtype=np.float64)
        n_rows = arr.shape[0]
        held = np.zeros_like(arr)
        if n_rows > 0:
            curr = arr[0].copy()
            held[0] = curr
            alpha = self.track_rate
            band = self.deadband
            for t in range(1, n_rows):
                step = alpha * (arr[t] - curr)
                move = np.sign(step) * np.maximum(np.abs(step) - band * alpha, 0.0)
                curr = curr + move
                held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0)
