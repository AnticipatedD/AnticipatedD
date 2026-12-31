import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from predictor import Predictor as BasePredictor


def _rank_rows(a):
    a = np.asarray(a, dtype=float)
    out = np.full_like(a, np.nan, dtype=float)
    for t in range(a.shape[0]):
        row = a[t]
        ok = np.isfinite(row)
        if ok.sum() > 2:
            out[t, ok] = pd.Series(row[ok]).rank(pct=True).to_numpy() - 0.5
        elif ok.sum() == 1:
            out[t, ok] = 0.0
    return out


def _demean(a):
    a = np.asarray(a, dtype=float)
    a = a - np.nanmean(a, axis=1, keepdims=True)
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)


class MyPredictor(Predictor):
    """
    Cross-sectional top/bottom classifier plus online-style novelty weighting.
    It learns which assets tend to be distinct in their feature behaviour and
    gives less weight to highly redundant profiles.
    """
    def _extract(self, features):
        keys = [k for k in features.columns.get_level_values(0).unique()
                if str(k).startswith("Feature.")]
        keys = sorted(keys, key=lambda x: int(str(x).split(".")[-1]))[:10]
        if not keys:
            raise ValueError("Expected MultiIndex columns with Feature.N at level 0.")
        mats = [features.xs(k, axis=1, level=0).to_numpy(dtype=float) for k in keys]
        x = np.stack(mats, axis=2)
        ranks = np.stack([_rank_rows(x[:, :, j]) for j in range(x.shape[2])], axis=2)
        # Feature disagreement and cross-feature geometry are additional signals.
        mean_rank = np.nanmean(ranks, axis=2, keepdims=True)
        disagreement = np.nanmean(np.abs(ranks - mean_rank), axis=2, keepdims=True)
        spread = np.nanstd(ranks, axis=2, keepdims=True)
        signs = np.sign(ranks)
        vote = np.nanmean(signs, axis=2, keepdims=True)
        return np.concatenate([ranks, mean_rank, disagreement, spread, vote], axis=2), x

    def train(self, features, target):
        X, raw = self._extract(features)
        y = np.asarray(target.to_numpy(dtype=float))
        yr = _rank_rows(y)
        # Keep top and bottom 30%; omit the ambiguous middle.
        lo = np.nanquantile(yr, 0.30, axis=1, keepdims=True)
        hi = np.nanquantile(yr, 0.70, axis=1, keepdims=True)
        labels = np.full(yr.shape, -1, dtype=int)
        labels[yr <= lo] = 0
        labels[yr >= hi] = 1
        valid = (labels >= 0) & np.isfinite(yr)
        A, b = X[valid], labels[valid]
        med = np.nanmedian(A, axis=0)
        med[~np.isfinite(med)] = 0.0
        A = np.where(np.isfinite(A), A, med)
        self.med_ = med
        self.model_ = LogisticRegression(C=0.07, max_iter=1200, class_weight="balanced")
        self.model_.fit(A, b)
        # Feature-profile uniqueness across the recent training window.
        recent = np.nan_to_num(raw[-min(300, len(raw)):], nan=0.0, posinf=0.0, neginf=0.0)
        prof = np.nanmean(recent, axis=0)
        prof -= prof.mean(axis=0, keepdims=True)
        prof /= np.linalg.norm(prof, axis=1, keepdims=True) + 1e-12
        self.profile_ = prof
        return self

    def predict(self, features):
        X, raw = self._extract(features)
        A = X.reshape(-1, X.shape[2])
        A = np.where(np.isfinite(A), A, self.med_)
        p = self.model_.predict_proba(A)[:, 1].reshape(X.shape[:2])
        # Novelty bonus: reward assets whose recent feature profile is less duplicated.
        sim = self.profile_ @ self.profile_.T
        np.fill_diagonal(sim, 0.0)
        positive_similarity = np.maximum(sim, 0.0)
        redundancy = positive_similarity.mean(axis=1)
        uniqueness = 1.0 / (1.0 + 2.0 * redundancy)
        # Keep probability direction, then centre cross-sectionally.
        score = (p - 0.5) * uniqueness[None, :]
        cols = features.columns.get_level_values(1).unique()
        return pd.DataFrame(_demean(score), index=features.index, columns=cols)
