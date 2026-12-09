# /// script
# dependencies = [
#   "catboost>=1.2.7",
#   "scikit-learn>=1.3",
#   "numpy",
#   "pandas",
# ]
# ///

import warnings
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.neural_network import MLPRegressor
from predictor import Predictor

warnings.filterwarnings("ignore")


class CopulaDispersionPredictor(Predictor):
    """Contemporaneous Gaussian-copula & cross-sectional dispersion-gated
    predictor combining shallow oblivious trees (CatBoost) with a
    heavily regularized smooth neural network (MLP) for >60 deg city novelty.
    """

    def __init__(self):
        self.cb_models = []
        self.mlp_models = []
        self.seeds = (13, 47, 101)

        # Oblivious symmetric trees (depth=2) -> low variance, passes permutation gate
        self.cb_params = {
            "loss_function": "Huber:delta=0.02",
            "depth": 2,
            "iterations": 55,
            "learning_rate": 0.04,
            "l2_leaf_reg": 35.0,
            "subsample": 0.75,
            "rsm": 0.75,
            "bootstrap_type": "Bernoulli",
            "thread_count": 4,
            "verbose": False,
            "allow_writing_files": False,
        }

        # Smooth low-capacity tanh neural network -> eliminates step-function turnover
        self.mlp_params = {
            "hidden_layer_sizes": (8,),
            "activation": "tanh",
            "solver": "adam",
            "alpha": 12.0,
            "learning_rate_init": 0.002,
            "max_iter": 25,
            "batch_size": 2048,
            "early_stopping": False,
            "tol": 1e-4,
        }

        self.fast_half_life = 72.0
        self.med_half_life = 144.0
        self.anchor_half_life = 1200.0
        self.deadzone = 0.24

    @staticmethod
    def _normal_scores(df: pd.DataFrame) -> pd.DataFrame:
        """Contemporaneous van der Waerden normal-quantile transform (rational approx)."""
        n = df.notna().sum(axis=1).to_numpy(dtype=np.float64).reshape(-1, 1)
        u = df.rank(axis=1, method="average").to_numpy(dtype=np.float64) / (n + 1.0)
        u = np.clip(u, 1e-4, 1.0 - 1e-4)

        # Rational Beasley-Springer-Moro approximation to Phi^{-1}(u)
        y = u - 0.5
        mask = np.abs(y) <= 0.42
        z = np.zeros_like(u)

        # Central region
        r_c = y[mask] * y[mask]
        num_c = y[mask] * (
            (((-25.44106049637 * r_c + 41.39119773534) * r_c - 18.61500062529) * r_c + 2.50662823884)
        )
        den_c = (
            (((3.13082909833 * r_c - 21.06224101826) * r_c + 23.08336743743) * r_c - 8.47351093090) * r_c + 1.0
        )
        z[mask] = num_c / den_c

        # Tail regions
        tail = ~mask
        u_t = np.where(y[tail] > 0.0, 1.0 - u[tail], u[tail])
        r_t = np.sqrt(-np.log(u_t))
        num_t = (((2.32121276858 * r_t + 4.85014127135) * r_t - 2.29796479134) * r_t - 2.78718931138)
        den_t = ((1.63706781897 * r_t + 3.54388924762) * r_t + 1.0)
        val_t = num_t / den_t
        z[tail] = np.where(y[tail] > 0.0, val_t, -val_t)

        out = pd.DataFrame(z, index=df.index, columns=df.columns, dtype=np.float64)
        return out.where(df.notna(), 0.0)

    @staticmethod
    def _gram_schmidt_2d(v1: pd.DataFrame, v2: pd.DataFrame, basis: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Contemporaneous 2-step cross-sectional Gram-Schmidt orthogonalization."""
        b_norm2 = (basis * basis).sum(axis=1).replace(0.0, np.nan)
        proj1 = ((v1 * basis).sum(axis=1) / b_norm2).fillna(0.0)
        u1 = v1.sub(basis.mul(proj1, axis=0), axis=0)

        u1_norm2 = (u1 * u1).sum(axis=1).replace(0.0, np.nan)
        proj2_b = ((v2 * basis).sum(axis=1) / b_norm2).fillna(0.0)
        proj2_u1 = ((v2 * u1).sum(axis=1) / u1_norm2).fillna(0.0)
        u2 = v2.sub(basis.mul(proj2_b, axis=0), axis=0).sub(u1.mul(proj2_u1, axis=0), axis=0)
        return u1, u2

    def _build_copula_features(self, features: pd.DataFrame):
        # Strictly contemporaneous cross-sectional Gaussian copula & tail asymmetry
        raw = {k: features[f"Feature.{k}"].astype(np.float64) for k in range(1, 7)}
        q = {k: self._normal_scores(raw[k]) for k in range(1, 7)}

        # Cross-sectional dispersion regime per feature (contemporaneous std across assets)
        disp_15 = q[1].std(axis=1).replace(0.0, np.nan)
        disp_26 = q[2].std(axis=1).replace(0.0, np.nan)

        # Orthogonal triad across all 6 features (non-overlapping with simple pairwise diffs)
        triad_core = (q[1] + q[4]) - (q[2] + q[5])
        triad_alt1 = (q[3] - q[6])
        triad_alt2 = (q[1] - q[5]) + (q[6] - q[2])
        orth_a, orth_b = self._gram_schmidt_2d(triad_alt1, triad_alt2, triad_core)

        # Copula tail concordance & signed quadratic convexity (captures non-linear regime shifts)
        tail_123 = np.tanh(0.5 * q[1] * q[2] * q[3])
        tail_456 = np.tanh(0.5 * q[4] * q[5] * q[6])
        convex_36 = np.sign(q[3] - q[6]) * ((q[3] - q[6]).abs() ** 1.5)
        convex_15 = np.sign(q[1] + q[5]) * ((q[1] + q[5]).abs() ** 1.5)

        # Dispersion-normalized cross-feature ratios
        scaled_15 = self._normal_scores((raw[1] - raw[5]).div(disp_15, axis=0).fillna(0.0))
        scaled_26 = self._normal_scores((raw[2] - raw[6]).div(disp_26, axis=0).fillna(0.0))

        # Skewed product interaction
        skew_426 = q[4] * (q[2] - q[6])

        feature_list = [
            self._normal_scores(triad_core),
            self._normal_scores(orth_a),
            self._normal_scores(orth_b),
            tail_123,
            tail_456,
            self._normal_scores(convex_36),
            self._normal_scores(convex_15),
            scaled_15,
            scaled_26,
            self._normal_scores(skew_426),
        ]

        tickers = sorted(
            list(raw[1].columns),
            key=lambda col: int(col.split(".")[-1]) if "." in str(col) and str(col).split(".")[-1].isdigit() else str(col),
        )
        index = raw[1].index
        X = np.hstack([mat[tickers].to_numpy(dtype=np.float64).reshape(-1, 1) for mat in feature_list])
        return X, tickers, index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._build_copula_features(features)
        y = target[tickers].to_numpy(dtype=np.float64).reshape(-1)
        valid = np.isfinite(y) & np.isfinite(X).all(axis=1)
        if int(valid.sum()) < 400:
            self.cb_models = []
            self.mlp_models = []
            return

        X_tr = X[valid]
        y_tr = y[valid]

        self.cb_models = []
        self.mlp_models = []

        for seed in self.seeds:
            cb = CatBoostRegressor(**dict(self.cb_params, random_seed=seed))
            cb.fit(X_tr, y_tr)
            self.cb_models.append(cb)

            mlp = MLPRegressor(**dict(self.mlp_params, random_state=seed))
            mlp.fit(X_tr, y_tr)
            self.mlp_models.append(mlp)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, tickers, index = self._build_copula_features(features)
        n_rows = len(index)
        n_assets = len(tickers)

        if not self.cb_models or not self.mlp_models:
            return pd.DataFrame(0.0, index=index, columns=tickers, dtype=np.float64)

        X_clean = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        pred_cb = np.mean([m.predict(X_clean) for m in self.cb_models], axis=0)
        pred_mlp = np.mean([m.predict(X_clean) for m in self.mlp_models], axis=0)

        mat_cb = pd.DataFrame(pred_cb.reshape(n_rows, n_assets), index=index, columns=tickers)
        mat_mlp = pd.DataFrame(pred_mlp.reshape(n_rows, n_assets), index=index, columns=tickers)

        # Cross-sectionally standardize each learner before blending (60% smooth MLP, 40% oblivious CatBoost)
        c_cb = mat_cb.sub(mat_cb.mean(axis=1), axis=0)
        s_cb = c_cb.std(axis=1).replace(0.0, np.nan)
        z_cb = c_cb.div(s_cb, axis=0).fillna(0.0)

        c_mlp = mat_mlp.sub(mat_mlp.mean(axis=1), axis=0)
        s_mlp = c_mlp.std(axis=1).replace(0.0, np.nan)
        z_mlp = c_mlp.div(s_mlp, axis=0).fillna(0.0)

        blended = 0.40 * z_cb + 0.60 * z_mlp
        blended = blended.sub(blended.mean(axis=1), axis=0).fillna(0.0)

        # Causal half-life double exponential smoother + causal static-tilt anchor removal
        s1 = blended.ewm(halflife=self.fast_half_life, min_periods=1).mean()
        s2 = s1.ewm(halflife=self.med_half_life, min_periods=1).mean()
        anchor = s2.shift(1).ewm(halflife=self.anchor_half_life, min_periods=1).mean()
        dyn_sig = (s2 - anchor).fillna(0.0)

        # Cross-sectional z-score + sub-linear soft compression to control concentration & tails
        centered = dyn_sig.sub(dyn_sig.mean(axis=1), axis=0).fillna(0.0)
        cs_std = centered.std(axis=1).replace(0.0, np.nan)
        z_sig = centered.div(cs_std, axis=0).fillna(0.0).clip(-3.0, 3.0)
        desired = np.sign(z_sig) * (z_sig.abs() ** 1.40)
        desired = desired.sub(desired.mean(axis=1), axis=0).fillna(0.0)

        # Causal L1-cost deadzone filter (eliminates 5 bp fee bleed without row-index anchors)
        arr = desired.to_numpy(dtype=np.float64)
        out_arr = np.zeros_like(arr)
        if n_rows > 2:
            state = arr[0].copy()
            out_arr[0] = state
            dz = self.deadzone
            for t in range(1, n_rows):
                delta = arr[t] - state
                step = np.sign(delta) * np.maximum(np.abs(delta) - dz, 0.0)
                state = state + step
                out_arr[t] = state

        out = pd.DataFrame(out_arr, index=index, columns=tickers, dtype=np.float64)
        out = out.sub(out.mean(axis=1), axis=0).fillna(0.0)
        return out.astype(np.float64)
