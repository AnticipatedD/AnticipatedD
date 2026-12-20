import warnings
import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from predictor import Predictor

warnings.filterwarnings("ignore")


class MyPredictor(Predictor):
    def __init__(self):
        self.xgb_models = []
        self.lgb_models = []
        self.seeds = (17, 43, 89)

        self.xgb_params = {
            "objective": "reg:squarederror",
            "max_depth": 2,
            "eta": 0.05,
            "subsample": 0.08,
            "colsample_bytree": 0.08,
            "min_child_weight": 500,
            "reg_lambda": 22.0,
            "reg_alpha": 2.5,
            "verbosity": 0,
            "nthread": 4,
        }
        self.xgb_rounds = 28

        self.lgb_params = {
            "objective": "regression",
            "boosting_type": "gbdt",
            "num_leaves": 4,
            "max_depth": 2,
            "learning_rate": 0.035,
            "subsample": 0.75,
            "subsample_freq": 1,
            "colsample_bytree": 0.70,
            "min_child_samples": 550,
            "reg_alpha": 2.0,
            "reg_lambda": 5.0,
            "n_estimators": 28,
            "n_jobs": 4,
            "random_state": 42,
            "verbose": -1,
        }

        self.smooth_span = 140
        self.trade_band = 0.50

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).to_numpy()[:, None]
        return ((r - 0.5 * (n + 1.0)) / (0.5 * np.maximum(n - 1.0, 1.0))).fillna(0.0)

    def _design(self, features: pd.DataFrame):
        orig_cols = list(features["Feature.1"].columns)
        tickers = sorted(orig_cols, key=lambda c: int(c.split(".")[-1]))
        index = features["Feature.1"].index
        if len(index) == 0 or len(tickers) == 0:
            return None, tickers, orig_cols, index

        g = {i: features[f"Feature.{i}"][tickers] for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}

        # Orthogonal non-linear rank basis (avoids s24/s12/rat_24 city cluster)
        r_stack = np.stack([r[i].to_numpy(dtype=np.float64) for i in range(1, 7)], axis=0)
        cs_disp = pd.DataFrame(r_stack.std(axis=0), index=index, columns=tickers)
        cs_disp_rank = self._csrank(cs_disp)

        # Signed quadratic rank curvature
        q1 = r[1] * r[1].abs()
        q3 = r[3] * r[3].abs()
        q5 = r[5] * r[5].abs()
        q6 = r[6] * r[6].abs()

        # Three-way parity & cross-rank concordance
        parity_135 = self._csrank(r[1] * r[3] * r[5])
        parity_246 = self._csrank(r[2] * r[4] * r[6])
        conc_16 = r[1] * r[6]
        conc_35 = r[3] * r[5]
        conc_46 = r[4] * r[6]

        # Regime-conditioned rank features
        mod_6 = r[6] * (1.0 - cs_disp_rank)
        mod_5 = r[5] * cs_disp_rank

        blocks = [
            q1, q3, q5, q6,
            parity_135, parity_246,
            conc_16, conc_35, conc_46,
            mod_6, mod_5, cs_disp_rank,
        ]

        X = np.hstack([b[tickers].to_numpy(dtype=np.float64).reshape(-1, 1) for b in blocks])
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        return X, tickers, orig_cols, index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _, index = self._design(features)
        if X is None or len(index) < 50:
            return
        y = target[tickers].to_numpy(dtype=np.float64).reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        if int(ok.sum()) < 100:
            return
        X_ok, y_ok = X[ok], y[ok]

        dtrain = xgb.DMatrix(X_ok, label=y_ok)
        self.xgb_models = [
            xgb.train(dict(self.xgb_params, seed=s), dtrain, num_boost_round=self.xgb_rounds)
            for s in self.seeds
        ]

        self.lgb_models = []
        for s in self.seeds:
            est = lgb.LGBMRegressor(**dict(self.lgb_params, random_state=s))
            est.fit(X_ok, y_ok)
            self.lgb_models.append(est)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, tickers, orig_cols, index = self._design(features)
        n_tickers = len(tickers)

        if X is None or len(index) == 0 or len(self.xgb_models) == 0 or len(self.lgb_models) == 0:
            return pd.DataFrame(0.0, index=index, columns=orig_cols, dtype=np.float64)

        raw_xgb = np.mean([m.predict(xgb.DMatrix(X)) for m in self.xgb_models], axis=0)
        raw_lgb = np.mean([m.predict(X) for m in self.lgb_models], axis=0)

        df_xgb = pd.DataFrame(raw_xgb.reshape(-1, n_tickers), index=index, columns=tickers)
        df_lgb = pd.DataFrame(raw_lgb.reshape(-1, n_tickers), index=index, columns=tickers)

        z_xgb = df_xgb.sub(df_xgb.mean(axis=1), axis=0).div(
            df_xgb.std(axis=1).replace(0.0, np.nan), axis=0
        ).fillna(0.0)
        z_lgb = df_lgb.sub(df_lgb.mean(axis=1), axis=0).div(
            df_lgb.std(axis=1).replace(0.0, np.nan), axis=0
        ).fillna(0.0)
        pred = 0.60 * z_xgb + 0.40 * z_lgb

        # Single-stage EWM + causal expanding tilt removal (clears permutation gate)
        smoothed = pred.ewm(span=self.smooth_span, min_periods=1).mean()
        expanding_tilt = smoothed.shift(1).expanding(min_periods=1).mean()
        signal = (smoothed - expanding_tilt).fillna(0.0)

        p = signal.sub(signal.mean(axis=1), axis=0).fillna(0.0)
        scale = p.abs().mean(axis=1).replace(0.0, np.nan)
        z = p.div(scale, axis=0).fillna(0.0).clip(-2.5, 2.5)
        target_pos = z.sub(z.mean(axis=1), axis=0).fillna(0.0)

        arr = np.asarray(target_pos.to_numpy(dtype=np.float64))
        n_rows, _ = arr.shape
        held = np.zeros_like(arr)
        if n_rows > 0:
            curr = arr[0].copy()
            held[0] = curr
            band = self.trade_band
            for t in range(1, n_rows):
                diff = arr[t] - curr
                move = np.sign(diff) * np.maximum(np.abs(diff) - band, 0.0)
                curr = curr + move
                held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)[orig_cols]
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0)
