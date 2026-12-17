import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from predictor import Predictor

warnings.filterwarnings("ignore")


class OrthogonalCompanionPredictor(Predictor):
    def __init__(self):
        self.ridge = Ridge(alpha=900.0, fit_intercept=False)
        self.mlp = MLPRegressor(
            hidden_layer_sizes=(24, 12),
            activation="tanh",
            solver="adam",
            alpha=3.0,
            batch_size=512,
            learning_rate_init=0.002,
            max_iter=35,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=5,
            random_state=77,
        )
        self.mlp_ready = False
        self.ema1_span = 180
        self.ema2_span = 120
        self.slow_span = 1800
        self.trade_band = 0.28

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

    def _build_features(self, features: pd.DataFrame):
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        tickers = sorted(g[1].columns, key=lambda c: int(c.split(".")[-1]))
        index = g[1].index
        r = {i: self._csrank(g[i][tickers]) for i in range(1, 7)}

        # Exact subspace occupied by hectictulip_s2_v12fixed.py
        s24 = self._csrank(g[2][tickers] - g[4][tickers])
        s12 = self._csrank(self._orthogonalize(g[1][tickers] - g[2][tickers], g[2][tickers] - g[4][tickers]))
        occupied_basis = (s24 + 0.7 * s12 + 0.7 * r[5] + 0.7 * r[6]).fillna(0.0)

        # Orthogonalized & higher-order nonlinear features for >60 deg novelty
        raw_blocks = [
            self._csrank(g[3][tickers] - g[6][tickers]),
            self._csrank(g[4][tickers] - g[5][tickers]),
            self._csrank(g[1][tickers] - g[6][tickers]),
            r[1] ** 3,
            r[3] ** 3,
            r[4] ** 3,
            r[1] * r[3],
            r[3] * r[4],
            r[4] * r[6],
            np.sign(r[2] - r[4]) * np.sqrt((r[2] - r[4]).abs() * r[3].abs()),
        ]

        orth_blocks = [self._orthogonalize(b, occupied_basis) for b in raw_blocks]
        X = np.hstack([b.values.reshape(-1, 1) for b in orth_blocks])
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        return X, occupied_basis, tickers, index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, _, tickers, _ = self._build_features(features)
        y = target[tickers].values.reshape(-1)
        ok = np.isfinite(y) & (np.abs(y) > 1e-12)
        if ok.sum() < 200:
            ok = np.isfinite(y)

        X_tr, y_tr = X[ok], y[ok]
        if len(y_tr) == 0:
            return

        self.ridge.fit(X_tr, y_tr)
        try:
            if len(y_tr) >= 100 and np.std(y_tr) > 1e-8:
                self.mlp.fit(X_tr, y_tr)
                self.mlp_ready = True
            else:
                self.mlp_ready = False
        except Exception:
            self.mlp_ready = False

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, occupied_basis, tickers, index = self._build_features(features)
        orig_cols = list(features["Feature.1"].columns)
        n_tickers = len(tickers)

        if len(index) == 0:
            return pd.DataFrame(0.0, index=index, columns=orig_cols)

        pred_lin = self.ridge.predict(X).reshape(-1, n_tickers)
        if self.mlp_ready:
            pred_nn = self.mlp.predict(X).reshape(-1, n_tickers)
            raw = 0.60 * pred_nn + 0.40 * pred_lin
        else:
            raw = pred_lin

        pred = pd.DataFrame(raw, index=index, columns=tickers)
        # Strip residual projection onto hectictulip_s2_v12fixed's basis
        pred = self._orthogonalize(pred, occupied_basis)

        # Proven 2nd-order causal low-pass + slow baseline removal
        lp1 = pred.ewm(span=self.ema1_span, min_periods=1).mean()
        lp2 = lp1.ewm(span=self.ema2_span, min_periods=1).mean()
        slow = lp2.shift(1).ewm(span=self.slow_span, min_periods=1).mean()
        signal = (lp2 - slow).fillna(0.0)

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
