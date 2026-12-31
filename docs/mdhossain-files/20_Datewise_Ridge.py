import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from predictor import Predictor as BasePredictor


def _rank_rows(a):
    a = np.asarray(a, dtype=float)
    out = np.full_like(a, np.nan, dtype=float)
    for t in range(a.shape[0]):
        row = a[t]
        ok = np.isfinite(row)
        if ok.sum() > 1:
            r = pd.Series(row[ok]).rank(pct=True).to_numpy() - 0.5
            out[t, ok] = r
        elif ok.sum() == 1:
            out[t, ok] = 0.0
    return out


def _demean(a):
    a = np.asarray(a, dtype=float)
    m = np.nanmean(a, axis=1, keepdims=True)
    z = a - m
    z[~np.isfinite(z)] = 0.0
    return z


class MyPredictor(Predictor):
    """
    Date-wise cross-sectional Ridge ranker with adaptive asset-group diversification.
    The group proxy is learned from feature-profile similarity, not from assumed city labels.
    """
    def _extract(self, features):
        keys = [k for k in features.columns.get_level_values(0).unique()
                if str(k).startswith("Feature.1")]
        keys = sorted(keys, key=lambda x: int(str(x).split(".")[-1]))[:12]
        if not keys:
            raise ValueError("Expected MultiIndex columns with Feature.N at level 0.")
        mats = []
        for k in keys:
            frame = features.xs(k, axis=1, level=0)
            mats.append(frame.to_numpy(dtype=float))
        x = np.stack(mats, axis=2)  # time x asset x feature
        # Cross-sectional ranks remove scale differences between cities/assets.
        r = np.stack([_rank_rows(x[:, :, j]) for j in range(x.shape[2])], axis=2)
        # Add robust temporal changes without future information.
        ema_blocks = []
        for span in (24, 96):
            for j in range(x.shape[2]):
                s = pd.DataFrame(x[:, :, j]).ewm(span=span, adjust=False, min_periods=1).mean().to_numpy()
                ema_blocks.append(_rank_rows(s))
        e = np.stack(ema_blocks, axis=2)
        return np.concatenate([r, e], axis=2), x

    def train(self, features, target):
        X, raw = self._extract(features)
        y = np.asarray(target.to_numpy(dtype=float))
        if y.shape != X.shape[:2]:
            raise ValueError("target must be timestamp x asset and align with feature columns.")
        yr = _rank_rows(y)
        valid = np.isfinite(yr)
        A = X[valid]
        b = yr[valid]
        med = np.nanmedian(A, axis=0)
        med[~np.isfinite(med)] = 0.0
        A = np.where(np.isfinite(A), A, med)
        self.med_ = med
        self.model_ = Ridge(alpha=18.0, fit_intercept=True)
        self.model_.fit(A, b)
        # Learn a stable feature-space similarity map for diversified ranking.
        flat = np.nan_to_num(raw[-min(240, len(raw)):], nan=0.0, posinf=0.0, neginf=0.0)
        profile = np.nanmean(flat, axis=0)
        profile = profile - profile.mean(axis=0, keepdims=True)
        norm = np.linalg.norm(profile, axis=1, keepdims=True) + 1e-12
        self.profile_ = profile / norm
        return self

    def predict(self, features):
        X, raw = self._extract(features)
        shape = X.shape[:2]
        A = X.reshape(-1, X.shape[2])
        A = np.where(np.isfinite(A), A, self.med_)
        pred = self.model_.predict(A).reshape(shape)
        # Softly suppress redundant asset profiles, preserving unique-city candidates.
        sim = self.profile_ @ self.profile_.T
        np.fill_diagonal(sim, 0.0)
        redundancy = np.maximum(sim, 0.0).mean(axis=1)
        novelty_weight = 1.0 / (1.0 + 1.5 * redundancy)
        pred = pred * novelty_weight[None, :]
        # Cross-sectional normalization makes the output comparable per timestamp.
        return pd.DataFrame(_demean(pred), index=features.index,
                            columns=features.columns.get_level_values(1).unique())
