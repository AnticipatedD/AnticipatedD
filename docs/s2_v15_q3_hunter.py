import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from predictor import Predictor

warnings.filterwarnings("ignore")


class MyPredictor(Predictor):
    def __init__(self):
        self.models = []
        self.seeds = (37, 83, 149, 227, 311)
        self.params = {
            "objective": "huber",
            "alpha": 0.015,
            "boosting_type": "gbdt",
            "extra_trees": True,
            "num_leaves": 4,
            "max_depth": 2,
            "learning_rate": 0.05,
            "subsample": 0.76,
            "subsample_freq": 1,
            "colsample_bytree": 0.72,
            "min_child_samples": 950,
            "reg_alpha": 2.2,
            "reg_lambda": 5.0,
            "n_estimators": 40,
            "n_jobs": 4,
            "verbose": 0,
        }
        # Proven [★ Q18] causal smoothing & 5bp turnover control
        self.ema1_span = 180
        self.ema2_span = 120
        self.slow_span = 1800
        self.trade_band = 0.28

    @staticmethod
    def _robust_tanh(df: pd.DataFrame) -> pd.DataFrame:
        med = df.median(axis=1)
        mad = (df.sub(med, axis=0)).abs().median(axis=1).replace(0.0, np.nan)
        z = df.sub(med, axis=0).div(1.4826 * mad, axis=0).fillna(0.0)
        return np.tanh(0.70 * z)

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).values.reshape(-1, 1)
        return ((r - 0.5 * (n + 1.0)) / (0.5 * np.maximum(n - 1.0, 1.0))).fillna(0.0)

    @staticmethod
    def _orthogonalize(target_df: pd.DataFrame, basis_df: pd.DataFrame) -> pd.DataFrame:
        num = (target_df * basis_df).sum(axis=1)
        den = (basis_df * basis_df).sum(axis=1).replace(0.0, np.nan)
        beta = (num / den).fillna(0.0)
        return target_df.sub(basis_df.mul(beta, axis=0), axis=0)

    def _design(self, features: pd.DataFrame):
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        t_feat = {i: self._robust_tanh(g[i]) for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}

        # Exact subspace occupied by [★ Q18] (hectictulip_s2_v12fixed.py) & crowded baseline
        s24 = self._csrank(g[2] - g[4])
        s12 = self._csrank(self._orthogonalize(g[1] - g[2], g[2] - g[4]))
        s13 = self._csrank(self._orthogonalize(g[1] - g[3], g[2] - g[4]))
        occupied_basis = (s24 + 0.75 * s12 + 0.65 * s13 + 0.85 * r[5] + 0.85 * r[6]).fillna(0.0)

        # Unexplored orthogonal nonlinear spreads & MAD-copula ratios
        energy = (t_feat[2].abs() + t_feat[3].abs() + t_feat[4].abs()) / 3.0
        rat_34 = self._csrank(self._orthogonalize((t_feat[3] - t_feat[4]) / (0.5 + energy), occupied_basis))
        rat_45 = self._csrank(self._orthogonalize((t_feat[4] - t_feat[5]) / (0.5 + energy), occupied_basis))
        rat_16 = self._csrank(self._orthogonalize((t_feat[1] - t_feat[6]) / (0.5 + energy), occupied_basis))
        rat_23 = self._csrank(self._orthogonalize((t_feat[2] - t_feat[3]) / (0.5 + energy), occupied_basis))

        # Orthogonalized geometric & cubic tail interactions
        geom_346 = self._orthogonalize(
            np.sign(t_feat[3] - t_feat[4]) * np.sqrt((t_feat[3] - t_feat[4]).abs() * r[6].abs()),
            occupied_basis,
        )
        geom_165 = self._orthogonalize(
            np.sign(t_feat[1] - t_feat[6]) * np.sqrt((t_feat[1] - t_feat[6]).abs() * r[5].abs()),
            occupied_basis,
        )
        cubic_35 = self._orthogonalize((r[3] ** 3) * r[5], occupied_basis)
        cubic_46 = self._orthogonalize((r[4] ** 3) * r[6], occupied_basis)
        prod_14 = self._orthogonalize(t_feat[1] * t_feat[4], occupied_basis)

        blocks = [
            rat_34,
            rat_45,
            rat_16,
            rat_23,
            geom_346,
            geom_165,
            cubic_35,
            cubic_46,
            prod_14,
        ]

        tickers = sorted(rat_34.columns, key=lambda c: int(c.split(".")[-1]))
        X = np.hstack([b[tickers].values.reshape(-1, 1) for b in blocks])
        return X, occupied_basis[tickers], tickers, rat_34.index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, _, tickers, _ = self._design(features)
        y = target[tickers].values.reshape(-1)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X_ok, y_ok = X[ok], y[ok]

        self.models = []
        for s in self.seeds:
            p = dict(self.params, random_state=s)
            est = lgb.LGBMRegressor(**p)
            est.fit(X_ok, y_ok)
            self.models.append(est)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        assert len(self.models) > 0
        X, occupied_basis, tickers, index = self._design(features)
        orig_cols = list(features["Feature.1"].columns)
        X_clean = np.nan_to_num(X, nan=0.0)

        raw = np.mean([m.predict(X_clean) for m in self.models], axis=0)
        pred = pd.DataFrame(raw.reshape(-1, len(tickers)), index=index, columns=tickers)

        # Strip 95% of [★ Q18]'s occupied subspace so correlation stays < 0.5 (new city)
        pred_orth = self._orthogonalize(pred, occupied_basis)
        pred = 0.95 * pred_orth + 0.05 * pred

        # Proven [★ Q18] 2nd-order causal low-pass + slow baseline removal
        lp1 = pred.ewm(span=self.ema1_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.ema2_span, min_periods=1).mean()
        slow = lp2.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        signal = (lp2 - slow).fillna(0.0)

        # Cross-sectional unit-variance scaling + 1.40 conviction power
        p = signal.sub(signal.mean(axis=1), axis=0).fillna(0.0)
        scale = p.std(axis=1).replace(0.0, np.nan)
        z = p.div(scale, axis=0).fillna(0.0).clip(-3.0, 3.0)
        target_pos = np.sign(z) * (z.abs() ** 1.40)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

        # Causal hysteresis no-trade band (0.28)
        arr = np.asarray(target_pos.values, dtype=np.float64)
        n_rows = arr.shape[0]
        held = arr.copy()
        if n_rows > 2:
            curr = arr[0].copy()
            band = self.trade_band
            for t in range(1, n_rows):
                diff = arr[t] - curr
                move = np.sign(diff) * np.maximum(np.abs(diff) - band, 0.0)
                curr = curr + move
                held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)[orig_cols]
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0)
