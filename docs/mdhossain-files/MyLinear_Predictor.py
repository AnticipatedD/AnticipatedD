import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor

from predictor import Predictor

warnings.filterwarnings("ignore")


class OrthogonalNonlinearPredictor(Predictor):
    """Nonlinear MLP + Ridge residual predictor orthogonalized against the
    crowded baseline rank subspace to achieve >60 deg City Novelty and
    positive net Sharpe under 5bp turnover costs.
    """

    def __init__(self):
        self.baseline_ridge = Ridge(alpha=6000.0, fit_intercept=False)
        self.nonlinear_ridge = Ridge(alpha=1010.0, fit_intercept=False)
        self.mlp = MLPRegressor(
            hidden_layer_sizes=(32, 16),
            activation="tanh",
            solver="adam",
            alpha=2.5,
            batch_size=712,
            learning_rate_init=0.035,
            max_iter=40,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=5,
            random_state=42,
        )
        self.mlp_ready = False
        self.ewm_span = 180  # Slower decay to cut 5bp L1 turnover drag in half

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).values.reshape(-1, 1)
        return (r - 0.5 * (n + 1)) / (0.5 * np.maximum(n - 1, 1))

    @staticmethod
    def _cszscore(df: pd.DataFrame) -> pd.DataFrame:
        mean = df.mean(axis=1).values.reshape(-1, 1)
        std = df.std(axis=1).values.reshape(-1, 1)
        z = (df - mean) / np.where(std > 1e-12, std, 1.0)
        return z.clip(-3.0, 3.0).fillna(0.0)

    def _build_features(self, features: pd.DataFrame):
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        tickers = sorted(list(g[1].columns))
        index = g[1].index

        r = {i: self._csrank(g[i][tickers]) for i in range(1, 7)}

        # Subspace A: Crowded linear baseline features (the 3.95 deg neighborhood)
        base_blocks = [
            r[6],
            r[1],
            self._csrank(g[1][tickers] - g[2][tickers]),
            self._csrank(g[3][tickers] - g[4][tickers]),
            self._csrank(g[1][tickers] - g[3][tickers]),
            r[5],
        ]

        # Subspace B: Purely nonlinear / interaction / regime features for novelty
        nl_blocks = []
        # 1. Cubic tail & sign-preserving square-root compression
        for i in range(1, 7):
            nl_blocks.append(r[i] ** 3)
            nl_blocks.append(np.sign(r[i]) * np.sqrt(np.abs(r[i])))

        # 2. All 15 pairwise rank products (captures joint extremes)
        for i in range(1, 7):
            for j in range(i + 1, 7):
                nl_blocks.append(r[i] * r[j])

        # 3. Cross-sectional skew & dispersion conditioning (same-hour only)
        for i in (3, 4, 5, 6):
            disp = self._csrank(g[i][tickers].std(axis=1).to_frame()).values
            nl_blocks.append(r[i] * disp)

        X_base = np.nan_to_num(
            np.hstack([b.values.reshape(-1, 1) for b in base_blocks]), 0.0
        )
        X_nl = np.nan_to_num(
            np.hstack([b.values.reshape(-1, 1) for b in nl_blocks]), 0.0
        )
        return X_base, X_nl, tickers, index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X_base, X_nl, tickers, _ = self._build_features(features)
        y = target[tickers].values.reshape(-1)

        valid = np.isfinite(y) & (np.abs(y) > 1e-12)
        if valid.sum() < 20:
            valid = np.isfinite(y)

        Xb_tr, Xnl_tr, y_tr = X_base[valid], X_nl[valid], y[valid]
        if len(y_tr) == 0:
            return

        # 1. Fit baseline model on crowded subspace and residualize target
        self.baseline_ridge.fit(Xb_tr, y_tr)
        y_resid = y_tr - self.baseline_ridge.predict(Xb_tr)

        # 2. Train nonlinear models strictly on the orthogonal target residual
        self.nonlinear_ridge.fit(Xnl_tr, y_resid)
        try:
            if len(y_resid) >= 100 and np.std(y_resid) > 1e-12:
                self.mlp.fit(Xnl_tr, y_resid)
                self.mlp_ready = True
            else:
                self.mlp_ready = False
        except Exception:
            self.mlp_ready = False

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X_base, X_nl, tickers, index = self._build_features(features)
        orig_cols = list(features["Feature.1"].columns)
        n_tickers = len(tickers)

        if len(index) == 0:
            return pd.DataFrame(0.0, index=index, columns=orig_cols)

        # Raw nonlinear residual prediction
        pred_nl_lin = self.nonlinear_ridge.predict(X_nl).reshape(-1, n_tickers)
        df_nl = self._cszscore(pd.DataFrame(pred_nl_lin, index=index, columns=tickers))

        if self.mlp_ready:
            pred_nn = self.mlp.predict(X_nl).reshape(-1, n_tickers)
            df_nn = self._cszscore(pd.DataFrame(pred_nn, index=index, columns=tickers))
            raw_sig = 0.80 * df_nn + 0.20 * df_nl
        else:
            raw_sig = df_nl

        # Cross-sectionally orthogonalize each hour against the crowded baseline prediction
        pred_base = self.baseline_ridge.predict(X_base).reshape(-1, n_tickers)
        b_mat = pred_base - pred_base.mean(axis=1, keepdims=True)
        s_mat = raw_sig.values - raw_sig.values.mean(axis=1, keepdims=True)

        b_norm_sq = np.sum(b_mat ** 2, axis=1, keepdims=True)
        proj = np.where(
            b_norm_sq > 1e-12,
            (np.sum(s_mat * b_mat, axis=1, keepdims=True) / b_norm_sq) * b_mat,
            0.0,
        )
        orth_sig = pd.DataFrame(s_mat - proj, index=index, columns=tickers)

        # Heavy causal smoothing (span=180) to keep 5bp turnover cost minimal
        smoothed = orth_sig.ewm(span=self.ewm_span, min_periods=1).mean()

        # Causal removal of static per-instrument tilt
        expanding_tilt = smoothed.shift(1).expanding(min_periods=1).mean()
        detilted = (smoothed - expanding_tilt).fillna(0.0)

        # Unit L2 normalization per row so position sizing never spikes turnover
        centered = detilted.sub(detilted.mean(axis=1), axis=0)
        norms = np.linalg.norm(centered.values, axis=1, keepdims=True)
        scaled = np.where(norms > 1e-12, centered.values / norms, 0.0)

        out = pd.DataFrame(scaled, index=index, columns=tickers)[orig_cols]
        out = out.sub(out.mean(axis=1), axis=0)
        return out.fillna(0.0)
