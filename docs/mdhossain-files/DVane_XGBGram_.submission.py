import warnings
import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from sklearn.linear_model import HuberRegressor
from predictor import Predictor

warnings.filterwarnings("ignore")


class MyPredictor(Predictor):
    def __init__(self):
        self.seeds = [11, 31, 99]
        self.xgb_models = []
        self.lgb_models = []
        self.hub_state = None
        self.r6_state = None
        self.o6_state = None
        self.xgb_params = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 0.017,
            "max_depth": 2,
            "eta": 0.035,
            "subsample": 0.78,
            "colsample_bytree": 0.82,
            "min_child_weight": 990,
            "reg_lambda": 22.0,
            "reg_alpha": 2.5,
            "tree_method": "hist",
            "max_bin": 53,
            "verbosity": 0,
            "nthread": 4,
        }
        self.xgb_rounds = 27
        self.lgb_params = {
            "objective": "huber",
            "alpha": 0.015,
            "boosting_type": "gbdt",
            "extra_trees": False,
            "num_leaves": 5,
            "max_depth": 2,
            "learning_rate": 0.035,
            "subsample": 0.78,
            "subsample_freq": 1,
            "colsample_bytree": 0.72,
            "min_child_samples": 928,
            "reg_alpha": 2.0,
            "reg_lambda": 22.0,
            "max_bin": 63,
            "n_estimators": 32,
            "n_jobs": 4,
            "verbose": -1,
        }
        self.ridge_lam = 8000.0
        self.hub_alpha = 1500.0
        self.rec_hl = 6000.0
        self.ema1_span = 220
        self.ema2_span = 140
        self.slow_span = 2200
        self.trade_band = 0.50

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).to_numpy()[:, None]
        return ((r - 0.5 * (n + 1.0)) / (0.5 * np.maximum(n - 1.0, 1.0))).fillna(0.0)

    @staticmethod
    def _robust_tanh(df: pd.DataFrame, k: float = 0.70) -> pd.DataFrame:
        med = df.median(axis=1)
        d = df.sub(med, axis=0)
        mad = d.abs().median(axis=1).replace(0.0, np.nan)
        return np.tanh(k * d.div(1.4826 * mad, axis=0).fillna(0.0))

    @staticmethod
    def _winsor_z(df: pd.DataFrame, c: float = 2.5) -> pd.DataFrame:
        d = df.sub(df.mean(axis=1), axis=0)
        sd = d.std(axis=1).replace(0.0, np.nan)
        return d.div(sd, axis=0).clip(-c, c).fillna(0.0)

    @staticmethod
    def _l2norm(df: pd.DataFrame) -> pd.DataFrame:
        d = df.sub(df.mean(axis=1), axis=0).fillna(0.0)
        n = np.sqrt((d * d).sum(axis=1)).replace(0.0, np.nan)
        return d.div(n, axis=0).fillna(0.0)

    @staticmethod
    def _orth(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
        den = (b * b).sum(axis=1).replace(0.0, np.nan)
        beta = ((a * b).sum(axis=1) / den).fillna(0.0)
        return a.sub(b.mul(beta, axis=0), axis=0).fillna(0.0)

    @staticmethod
    def _stack(blocks, cols) -> np.ndarray:
        X = np.hstack([b[cols].to_numpy(dtype=np.float64).reshape(-1, 1) for b in blocks])
        return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    @staticmethod
    def _zrow(raw_1d: np.ndarray, n_cols: int) -> np.ndarray:
        a = raw_1d.reshape(-1, n_cols).astype(np.float64)
        a = a - np.nanmean(a, axis=1, keepdims=True)
        sd = np.nanstd(a, axis=1, keepdims=True)
        sd = np.where(sd < 1e-12, 1.0, sd)
        return np.nan_to_num(a / sd, nan=0.0).reshape(-1)

    @staticmethod
    def _recency_w(n_rows: int, n_cols: int, hl: float, ok: np.ndarray) -> np.ndarray:
        wr = 0.5 ** ((n_rows - 1 - np.arange(n_rows, dtype=np.float64)) / hl)
        w = np.repeat(wr, n_cols)[ok]
        return w / max(float(w.mean()), 1e-12)

    @staticmethod
    def _fit_ridge(Xok: np.ndarray, yok: np.ndarray, lam: float, w: np.ndarray = None):
        mu = Xok.mean(axis=0, keepdims=True)
        sd = np.where(Xok.std(axis=0, keepdims=True) < 1e-8, 1.0, Xok.std(axis=0, keepdims=True))
        Xn = (Xok - mu) / sd
        Xw = Xn if w is None else Xn * w[:, None]
        A = Xw.T @ Xn + lam * np.eye(Xn.shape[1])
        b = Xw.T @ yok
        try:
            coef = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            coef = np.linalg.lstsq(A, b, rcond=None)[0]
        return mu, sd, coef

    def _design(self, features: pd.DataFrame):
        orig_cols = list(features["Feature.1"].columns)
        cols = sorted(orig_cols, key=lambda c: int(c.split(".")[-1]))
        index = features["Feature.1"].index
        if len(index) == 0 or len(cols) == 0:
            return None, None, cols, orig_cols, index
        g = {i: features[f"Feature.{i}"][cols] for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}
        t = {i: self._robust_tanh(g[i], 0.70) for i in range(1, 7)}
        w = {i: self._winsor_z(g[i], 2.5) for i in range(1, 7)}
        l = {i: self._l2norm(g[i]) for i in range(1, 7)}

        s24_r = self._csrank(g[2] - g[4])
        s12_r = self._csrank(g[1] - g[2])
        energy = (t[1].abs() + t[3].abs() + t[4].abs()) / 3.0
        rat_24 = self._csrank((t[2] - t[4]) / (0.5 + energy))
        rat_31 = self._csrank((t[3] - t[1]) / (0.5 + energy))
        rat_42 = self._csrank((t[4] - t[2]) / (0.5 + energy))
        geom_246 = np.sign(t[2] - t[4]) * np.sqrt((t[2] - t[4]).abs() * r[6].abs())
        geom_315 = np.sign(t[3] - t[1]) * np.sqrt((t[3] - t[1]).abs() * r[5].abs())

        b_main = [
            rat_24, rat_31, rat_42, geom_246, geom_315, s24_r, s12_r,
            (r[2] - r[3]) * r[6], (r[2] - r[4]) * r[5], t[5] * t[6], t[2] * t[6], r[6] - r[5], t[6],
            w[2] * r[4], w[1] * r[3], (w[2] - w[4]) * r[6], (w[1] - w[3]) * r[5], w[5] * r[6],
            l[5], l[6], l[2] - l[4], l[1] - l[3],
        ]

        f_arr = np.stack([w[i].to_numpy(dtype=np.float64) for i in (1, 2, 3, 4)], axis=0)
        f_mean = pd.DataFrame(f_arr.mean(axis=0), index=index, columns=cols)
        f_std = pd.DataFrame(f_arr.std(axis=0), index=index, columns=cols)
        f_rng = pd.DataFrame(f_arr.max(axis=0) - f_arr.min(axis=0), index=index, columns=cols)
        d24, d12 = g[2] - g[4], g[1] - g[2]
        o_mean = self._winsor_z(self._orth(self._orth(f_mean, d24), d12))
        o_std = self._winsor_z(self._orth(self._orth(f_std, d24), d12))
        o_rng = self._winsor_z(self._orth(self._orth(f_rng, d24), d12))
        o_13 = self._winsor_z(self._orth(self._orth(g[1] - g[3], d24), d12))
        o_23 = self._winsor_z(self._orth(self._orth(g[2] - g[3], d24), d12))
        b_orth = [
            o_mean, o_std, o_rng, o_13, o_23,
            o_std * r[6], o_std * r[5], o_mean * r[6], o_mean * r[5],
            l[5], l[6], r[5] * r[6],
        ]
        return self._stack(b_main, cols), self._stack(b_orth, cols), cols, orig_cols, index

    def _postprocess(self, blend_1d: np.ndarray, index, cols, orig_cols) -> pd.DataFrame:
        pred = pd.DataFrame(blend_1d.reshape(-1, len(cols)), index=index, columns=cols, dtype=np.float64)
        lp1 = pred.ewm(span=self.ema1_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.ema2_span, min_periods=1).mean()
        slow = lp2.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        sig = (lp2 - slow).fillna(0.0)
        p = sig.sub(sig.mean(axis=1), axis=0).fillna(0.0)
        scale = p.abs().mean(axis=1).replace(0.0, np.nan)
        z = p.div(scale, axis=0).fillna(0.0).clip(-2.5, 2.5)
        tp = z.sub(z.mean(axis=1), axis=0).fillna(0.0)

        arr = tp.to_numpy(dtype=np.float64)
        held = np.zeros_like(arr)
        if arr.shape[0] > 0:
            curr = arr[0].copy()
            held[0] = curr
            band = self.trade_band
            for t in range(1, arr.shape[0]):
                diff = arr[t] - curr
                curr = curr + np.sign(diff) * np.maximum(np.abs(diff) - band, 0.0)
                held[t] = curr

        out = pd.DataFrame(held, index=index, columns=cols, dtype=np.float64)[orig_cols]
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0)

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        Xm, Xo, cols, _, index = self._design(features)
        if Xm is None or len(index) < 5:
            return
        n_rows, n_cols = len(index), len(cols)
        y = target[cols].to_numpy(dtype=np.float64).reshape(-1)
        ok_m = np.isfinite(y) & np.isfinite(Xm).all(axis=1)
        ok_o = np.isfinite(y) & np.isfinite(Xo).all(axis=1)
        if int(ok_m.sum()) < 20 or int(ok_o.sum()) < 20:
            return

        Xm32 = Xm[ok_m].astype(np.float32)
        ym32 = y[ok_m].astype(np.float32)
        dtrain = xgb.DMatrix(Xm32, label=ym32)
        self.xgb_models = [
            xgb.train(dict(self.xgb_params, seed=s), dtrain, num_boost_round=self.xgb_rounds)
            for s in self.seeds
        ]
        self.lgb_models = []
        for s in self.seeds:
            est = lgb.LGBMRegressor(**dict(self.lgb_params, random_state=s))
            est.fit(Xm32, ym32)
            self.lgb_models.append(est)

        Xm_ok, ym_ok = Xm[ok_m], y[ok_m]
        mu_h = Xm_ok.mean(axis=0, keepdims=True)
        sd_h = np.where(Xm_ok.std(axis=0, keepdims=True) < 1e-8, 1.0, Xm_ok.std(axis=0, keepdims=True))
        hub = HuberRegressor(alpha=self.hub_alpha, epsilon=1.35, max_iter=150, fit_intercept=False)
        hub.fit((Xm_ok - mu_h) / sd_h, ym_ok)
        self.hub_state = (mu_h, sd_h, hub)

        wm = self._recency_w(n_rows, n_cols, self.rec_hl, ok_m)
        self.r6_state = self._fit_ridge(Xm_ok, ym_ok, self.ridge_lam, wm)

        wo = self._recency_w(n_rows, n_cols, self.rec_hl, ok_o)
        self.o6_state = self._fit_ridge(Xo[ok_o], y[ok_o], self.ridge_lam, wo)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        Xm, Xo, cols, orig_cols, index = self._design(features)
        if Xm is None or self.hub_state is None:
            return pd.DataFrame(0.0, index=index, columns=orig_cols, dtype=np.float64)
        n_cols = len(cols)
        Xm32 = Xm.astype(np.float32)

        dx = xgb.DMatrix(Xm32)
        p_x = self._zrow(np.mean([m.predict(dx) for m in self.xgb_models], axis=0), n_cols)
        p_l = self._zrow(np.mean([m.predict(Xm32) for m in self.lgb_models], axis=0), n_cols)

        mu_h, sd_h, hub = self.hub_state
        p_h = self._zrow(hub.predict((Xm - mu_h) / sd_h), n_cols)

        mu_r, sd_r, c_r = self.r6_state
        p_r = self._zrow(((Xm - mu_r) / sd_r) @ c_r, n_cols)

        mu_o, sd_o, c_o = self.o6_state
        p_o = self._zrow(((Xo - mu_o) / sd_o) @ c_o, n_cols)

        blend = 0.05 * p_x + 0.35 * p_l + 0.20 * p_h + 0.30 * p_r + 0.10 * p_o
        return self._postprocess(blend, index, cols, orig_cols)
