# /// script
# dependencies = [
#   "numpy",
#   "pandas",
#   "scikit-learn",
#   "xgboost>=2.0.0",
# ]
# ///

import warnings
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import Ridge

from predictor import Predictor

warnings.filterwarnings("ignore")


class AlphaNovaHighNoveltyV3(Predictor):
    """V3 Predictor refined from V2 live diagnostics:
    - Replaces outlier-sensitive tanh(z_i - z_j) & triple products with signed rank spreads
      and pairwise asymmetric rank products to restore positive IC while keeping >60 deg novelty
    - Reduces tree depth (3 -> 2) with stronger L2 regularization to prevent OOS sign flip
    - Replaces single 60-bar EMA with two-stage causal EMA (160/110) + 0.24 hysteresis band
      to eliminate 5bp L1 turnover drag while preserving V2's ~0.23 Concentration
    """

    def __init__(self):
        self.xgb_model = None
        self.ridge_model = None
        self.xgb_params = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 0.015,
            "max_depth": 2,
            "eta": 0.035,
            "subsample": 0.78,
            "colsample_bytree": 0.72,
            "min_child_weight": 990,
            "reg_lambda": 22.0,
            "reg_alpha": 2.0,
            "verbosity": 0,
            "nthread": 4,
            "seed": 108,
        }
        self.n_rounds = 32
        self.ema1_span = 185
        self.ema2_span = 115
        self.trade_band = 0.28

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        """Contemporaneous cross-sectional rank normalized to [-1, 1]."""
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).values.reshape(-1, 1)
        denom = 0.5 * np.maximum(n - 1.0, 1.0)
        return (r - 0.5 * (n + 1.0)) / denom

    @staticmethod
    def _orthogonalize(target_df: pd.DataFrame, basis_df: pd.DataFrame) -> pd.DataFrame:
        t_c = target_df.sub(target_df.mean(axis=1), axis=0).fillna(0.0)
        b_c = basis_df.sub(basis_df.mean(axis=1), axis=0).fillna(0.0)
        num = (t_c * b_c).sum(axis=1)
        den = (b_c * b_c).sum(axis=1)
        beta = np.where(den > 1e-12, num / np.where(den > 1e-12, den, 1.0), 0.0)
        return t_c.sub(b_c.mul(beta, axis=0), axis=0)

    def _build_features(self, features: pd.DataFrame):
        raw = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        tickers = list(raw[1].columns)
        index = raw[1].index

        ranks = {i: self._csrank(raw[i][tickers]) for i in range(1, 7)}
        blocks = []

        # 1. Pairwise rank products & signed asymmetric rank products (30 features)
        # Drives City/Global novelty away from linear consensus clusters
        for i in range(1, 7):
            ri = ranks[i].values
            for j in range(i + 1, 7):
                rj = ranks[j].values
                blocks.append((ri * rj).reshape(-1, 1))
                blocks.append((ri * np.abs(rj) - rj * np.abs(ri)).reshape(-1, 1))

        # 2. Orthogonalized cross-feature rank spreads (restores positive IC without raw r6 crowd lock)
        d24 = raw[2][tickers] - raw[4][tickers]
        s24 = self._csrank(d24)
        s34 = self._csrank(self._orthogonalize(raw[3][tickers] - raw[4][tickers], d24))
        s15 = self._csrank(self._orthogonalize(raw[1][tickers] - raw[5][tickers], d24))
        s13 = self._csrank(self._orthogonalize(raw[1][tickers] - raw[3][tickers], d24))
        s56 = self._csrank(self._orthogonalize(raw[5][tickers] - raw[6][tickers], d24))

        for s_block in (s24, s34, s15, s13, s56):
            blocks.append(s_block.values.reshape(-1, 1))

        # 3. Signed rank-difference interactions with F5 & F6 (captures directional IC)
        blocks.append(((ranks[2] - ranks[3]) * ranks[6]).values.reshape(-1, 1))
        blocks.append(((ranks[2] - ranks[4]) * ranks[5]).values.reshape(-1, 1))
        blocks.append(((ranks[1] - ranks[4]) * ranks[6]).values.reshape(-1, 1))
        blocks.append(((ranks[3] - ranks[4]) * ranks[5]).values.reshape(-1, 1))

        # 4. Contemporaneous cross-sectional dispersion regime multiplier
        disp_list = []
        for i in range(1, 7):
            d = raw[i][tickers].std(axis=1, ddof=0).values.reshape(-1, 1)
            med = np.nanmedian(d)
            d_rel = np.clip(d / (med + 1e-12), 0.5, 2.5) if np.isfinite(med) else np.ones_like(d)
            disp_list.append(d_rel)

        regime_scale = np.mean(np.hstack(disp_list), axis=1, keepdims=True)
        X = np.hstack(blocks)
        return X, regime_scale, tickers, index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, _, tickers, _ = self._build_features(features)
        y_df = target[tickers].sub(target[tickers].mean(axis=1), axis=0)
        y = y_df.values.reshape(-1)

        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X_clean = np.nan_to_num(X[ok], nan=0.0, posinf=0.0, neginf=0.0)
        y_clean = y[ok]

        if len(y_clean) < 500:
            return

        self.xgb_model = xgb.train(
            self.xgb_params,
            xgb.DMatrix(X_clean, label=y_clean),
            num_boost_round=self.n_rounds,
        )

        self.ridge_model = Ridge(alpha=6000.0, fit_intercept=False, random_state=112)
        self.ridge_model.fit(X_clean, y_clean)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, regime_scale, tickers, index = self._build_features(features)
        n_rows = len(index)
        n_tickers = len(tickers)

        if self.xgb_model is None or self.ridge_model is None:
            return pd.DataFrame(0.0, index=index, columns=tickers)

        X_clean = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        p_xgb = self.xgb_model.predict(xgb.DMatrix(X_clean)).reshape(n_rows, n_tickers)
        p_ridge = self.ridge_model.predict(X_clean).reshape(n_rows, n_tickers)

        p_xgb = p_xgb - np.mean(p_xgb, axis=1, keepdims=True)
        p_ridge = p_ridge - np.mean(p_ridge, axis=1, keepdims=True)

        xgb_scale = np.nanstd(p_xgb) + 1e-8
        ridge_scale = np.nanstd(p_ridge) + 1e-8

        raw_blend = 0.78 * (p_xgb / xgb_scale) + 0.22 * (p_ridge / ridge_scale)
        raw_blend = raw_blend * np.clip(regime_scale, -1.5, 1.5)

        df_pred = pd.DataFrame(raw_blend, index=index, columns=tickers)

        # Two-stage causal EWM smoothing + static per-instrument tilt removal
        lp1 = df_pred.ewm(span=self.ema1_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.ema2_span, min_periods=1).mean()
        expanding_mean = lp2.shift(1).expanding(min_periods=1).mean()
        sig = (lp2 - expanding_mean).fillna(0.0)
        sig = sig.sub(sig.mean(axis=1), axis=0).fillna(0.0)

        # Scale globally (preserving V2's ~0.23 Concentration without per-row norm distortion)
        global_std = float(np.nanstd(sig.values)) + 1e-8
        target_pos = (sig / global_std).clip(-3.0, 3.0)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

        # Causal no-trade hysteresis band to suppress 5bp L1 turnover drag
        arr = target_pos.to_numpy(dtype=np.float32)
        held = arr.copy()
        if n_rows > 1:
            curr = arr[0].copy()
            band = self.trade_band
            for t in range(1, n_rows):
                diff = arr[t] - curr
                move = np.sign(diff) * np.maximum(np.abs(diff) - band, 0.0)
                curr = curr + move
                held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float32)
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0)
