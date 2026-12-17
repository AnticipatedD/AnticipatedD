import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from predictor import Predictor

warnings.filterwarnings("ignore")


class MyPredictor(Predictor):
    def __init__(self):
        self.hgb_models = []
        self.hgb_seeds = (101, 202, 303, 404)
        self.hgb_params = {
            "loss": "squared_error",
            "learning_rate": 0.035,
            "max_iter": 43,
            "max_leaf_nodes": 4,
            "max_depth": 2,
            "min_samples_leaf": 998,
            "l2_regularization": 32.0,
            "max_bins": 64,
            "early_stopping": False,
        }
        self.rff_ridge = Ridge(alpha=2500.0, fit_intercept=False)
        self.rff_W = None
        self.rff_b = None
        self.n_rff = 48

    @staticmethod
    def _logit_cdf(df: pd.DataFrame) -> pd.DataFrame:
        ranks = df.rank(axis=1, method="average")
        counts = df.notna().sum(axis=1).values.reshape(-1, 1)
        u = np.clip(ranks / (counts + 1.0), 0.02, 0.98)
        logit = np.log(u / (1.0 - u))
        return pd.DataFrame(logit, index=df.index, columns=df.columns).fillna(0.0)

    def _extract_features(self, features: pd.DataFrame):
        raw = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        tickers = sorted(raw[1].columns, key=lambda c: int(c.split(".")[-1]))
        index = raw[1].index

        # 1. Cross-sectional empirical logit-CDF transforms
        lt = {i: self._logit_cdf(raw[i][tickers]) for i in range(1, 7)}

        # 2. Same-hour cross-sectional dispersion across features (aids IC Dispersion)
        disp_series = sum(raw[i][tickers].std(axis=1) for i in range(1, 7)) / 6.0
        disp_z = (
            (disp_series - disp_series.expanding(min_periods=1).mean())
            / disp_series.expanding(min_periods=1).std().replace(0.0, np.nan)
        ).fillna(0.0).clip(-2.0, 2.0)

        # 3. Orthogonal polynomial & cross-moment basis
        feat_list = [
            lt[1],
            lt[2],
            lt[3],
            lt[4],
            lt[5],
            lt[6],
            lt[2] - lt[4],
            lt[1] - lt[3],
            lt[5] + lt[6],
            np.tanh(lt[2] * lt[6]),
            np.tanh(lt[1] * lt[5]),
            np.tanh(lt[3] * lt[4]),
            lt[6].mul(disp_z, axis=0),
            (lt[2] - lt[4]).mul(disp_z, axis=0),
        ]

        X = np.hstack([f.values.reshape(-1, 1) for f in feat_list])
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        return X, tickers, index

    def _rff_transform(self, X: np.ndarray) -> np.ndarray:
        if self.rff_W is None:
            rng = np.random.default_rng(789)
            n_cols = X.shape[1]
            self.rff_W = rng.normal(loc=0.0, scale=0.35, size=(n_cols, self.n_rff))
            self.rff_b = rng.uniform(low=0.0, high=2.0 * np.pi, size=(1, self.n_rff))
        proj = X @ self.rff_W + self.rff_b
        return np.sqrt(2.0 / self.n_rff) * np.cos(proj)

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._extract_features(features)
        y = target[tickers].values.reshape(-1)

        valid = np.isfinite(y) & (np.abs(y) > 1e-12)
        if valid.sum() < 600:
            valid = np.isfinite(y)

        X_tr = X[valid]
        y_tr = y[valid]

        self.hgb_models = []
        for seed in self.hgb_seeds:
            model = HistGradientBoostingRegressor(**self.hgb_params, random_state=seed)
            model.fit(X_tr, y_tr)
            self.hgb_models.append(model)

        Z_rff = self._rff_transform(X_tr)
        self.rff_ridge.fit(Z_rff, y_tr)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, tickers, index = self._extract_features(features)
        orig_cols = list(features["Feature.1"].columns)
        n_assets = len(tickers)

        if len(index) == 0:
            return pd.DataFrame(0.0, index=index, columns=orig_cols)

        pred_hgb = np.mean([m.predict(X) for m in self.hgb_models], axis=0).reshape(-1, n_assets)
        pred_rff = self.rff_ridge.predict(self._rff_transform(X)).reshape(-1, n_assets)

        df_hgb = pd.DataFrame(pred_hgb, index=index, columns=tickers)
        df_rff = pd.DataFrame(pred_rff, index=index, columns=tickers)

        # Standardize each model cross-sectionally before combining
        s_hgb = df_hgb.sub(df_hgb.mean(axis=1), axis=0).div(
            df_hgb.std(axis=1).replace(0.0, np.nan), axis=0
        ).fillna(0.0)
        s_rff = df_rff.sub(df_rff.mean(axis=1), axis=0).div(
            df_rff.std(axis=1).replace(0.0, np.nan), axis=0
        ).fillna(0.0)

        combined = 0.72 * s_hgb + 0.28 * s_rff

        # Multi-horizon causal exponential smoothing + slow baseline subtraction
        ema_short = combined.ewm(span=150, min_periods=1).mean()
        ema_med = ema_short.ewm(span=110, min_periods=1).mean()
        ema_long = ema_med.shift(1).ewm(span=2000, min_periods=1).mean()
        trend = (ema_med - ema_long).fillna(0.0)

        # Cross-sectional z-score and soft-threshold shrinkage for turnover control
        centered = trend.sub(trend.mean(axis=1), axis=0).fillna(0.0)
        vol = centered.std(axis=1).replace(0.0, np.nan)
        z = centered.div(vol, axis=0).fillna(0.0).clip(-3.0, 3.0)

        # Smooth soft-deadband (suppresses noise around zero) + tanh saturation
        shrunk = np.sign(z) * np.maximum(z.abs() - 2.25, 2.25)
        shaped = np.tanh(shrunk * 1.35)

        # State-free causal rate-limiter to curb 5bp hourly L1 turnover
        vals = np.asarray(shaped.values, dtype=np.float64)
        n_rows = vals.shape[0]
        filtered = vals.copy()
        if n_rows > 2:
            pos = vals[0].copy()
            step_threshold = 0.32
            for t in range(1, n_rows):
                delta = vals[t] - pos
                adj = np.sign(delta) * np.maximum(np.abs(delta) - step_threshold, 0.0)
                pos = pos + adj
                filtered[t] = pos

        out = pd.DataFrame(filtered, index=index, columns=tickers, dtype=np.float64)[orig_cols]
        out = out.sub(out.mean(axis=1), axis=0).fillna(0.0)
        return out
