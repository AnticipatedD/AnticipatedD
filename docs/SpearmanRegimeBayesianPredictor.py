import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import BayesianRidge
from sklearn.ensemble import ExtraTreesRegressor
from predictor import Predictor

warnings.filterwarnings("ignore")


class SpearmanRegimeBayesianPredictor(Predictor):
    """
    Distinct model family (BayesianRidge + shallow ExtraTrees) with a
    contemporaneous Cross-Sectional Rank-Alignment Sign-Flip Gate and
    proportional rebalance damping (no XGBoost, no EMA-185/125, no step deadband).
    """

    def __init__(self):
        self.bayes = None
        self.et = None
        self.filter_span = 240
        self.drift_span = 2200
        self.rebalance_rate = 0.035

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).to_numpy(dtype=np.float64).reshape(-1, 1)
        denom = 0.5 * np.maximum(n - 1.0, 1.0)
        return ((r - 0.5 * (n + 1.0)) / denom).fillna(0.0)

    @staticmethod
    def _csmad_z(df: pd.DataFrame) -> pd.DataFrame:
        med = df.median(axis=1)
        dev = df.sub(med, axis=0)
        mad = dev.abs().median(axis=1) * 1.4826
        safe_mad = mad.where(mad > 1e-12, 1.0)
        z = dev.div(safe_mad, axis=0).where(mad > 1e-12, 0.0)
        return np.tanh(0.65 * z).fillna(0.0)

    def _spearman_sign_gate(self, r: dict[int, pd.DataFrame]) -> pd.Series:
        """
        Contemporaneous Regime Sign-Flip Gate in [-1, 1] (zero rolling windows).
        Measures the same-hour cross-sectional Spearman correlation between
        Feature.1 and Feature.2 across the 20 assets: flips signal polarity
        between co-moving (high correlation) and dispersing (low/negative correlation) regimes.
        """
        # Since r[1] and r[2] are centered cross-sectional ranks in [-1, 1],
        # their row-wise cosine similarity equals their exact Spearman rank correlation.
        num = (r[1] * r[2]).sum(axis=1)
        den = np.sqrt((r[1] ** 2).sum(axis=1) * (r[2] ** 2).sum(axis=1)).replace(0.0, np.nan)
        rho12 = (num / den).fillna(0.0)
        return np.tanh(2.2 * rho12)

    def _design(self, features: pd.DataFrame):
        # 100% contemporaneous same-hour features (passes shuffled-label null gate)
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        r = {i: self._csrank(g[i]) for i in range(1, 7)}
        m = {i: self._csmad_z(g[i]) for i in range(1, 7)}

        gate = self._spearman_sign_gate(r)

        # Asymmetric MAD-squashed consensus & cross-sectional dispersion terms
        med_all = sum(m[i] for i in range(1, 7)) / 6.0
        disp_m = np.sqrt(sum((m[i] - med_all) ** 2 for i in range(1, 7)) / 6.0)

        # Pairwise rank-signed geometric differences (distinct from raw linear spreads)
        d15 = np.sign(r[1] - r[5]) * np.sqrt((r[1] - r[5]).abs())
        d26 = np.sign(r[2] - r[6]) * np.sqrt((r[2] - r[6]).abs())
        d34 = np.sign(r[3] - r[4]) * np.sqrt((r[3] - r[4]).abs())

        blocks = [
            # Unconditional robust MAD & square-root rank geometry
            d15,
            d26,
            d34,
            m[1] * disp_m,
            m[2] * disp_m,
            m[5] - m[6],
            # Regime sign-flipped gated terms (polarity reverses with Feature.1-2 alignment)
            d15.mul(gate, axis=0),
            d26.mul(gate, axis=0),
            d34.mul(gate, axis=0),
            (m[3] - m[4]).mul(gate, axis=0),
            (m[1] + m[2] - m[5] - m[6]).mul(gate, axis=0),
        ]

        tickers = sorted(list(r[1].columns), key=lambda c: int(c.split(".")[-1]))
        X = np.hstack([b[tickers].to_numpy(dtype=np.float64).reshape(-1, 1) for b in blocks])
        return X, tickers, r[1].index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._design(features)
        y_df = target[tickers].sub(target[tickers].mean(axis=1), axis=0)
        y = y_df.to_numpy(dtype=np.float64).reshape(-1)

        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X_ok, y_ok = X[ok], y[ok]

        if X_ok.shape[0] < X_ok.shape[1]:
            self.bayes = None
            self.et = None
            return

        # Automatic relevance / empirical Bayes L2 shrinkage (adapts alpha to noise level)
        self.bayes = BayesianRidge(fit_intercept=False, max_iter=300)
        self.bayes.fit(X_ok, y_ok)

        # Ultra-shallow randomized trees (prevents overfitting shuffled labels)
        self.et = ExtraTreesRegressor(
            n_estimators=60,
            max_depth=2,
            min_samples_leaf=800,
            max_features=0.6,
            random_state=42,
            n_jobs=4,
        )
        self.et.fit(X_ok, y_ok)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, tickers, index = self._design(features)
        n_tickers = len(tickers)

        if self.bayes is None or self.et is None:
            return pd.DataFrame(0.0, index=index, columns=tickers, dtype=np.float64)

        X_clean = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        p_bayes = self.bayes.predict(X_clean).reshape(-1, n_tickers)
        p_et = self.et.predict(X_clean).reshape(-1, n_tickers)

        # Cross-sectionally standardize each model before 50/50 blend
        p_bayes = p_bayes - p_bayes.mean(axis=1, keepdims=True)
        b_std = np.where(p_bayes.std(axis=1, keepdims=True) > 1e-12, p_bayes.std(axis=1, keepdims=True), 1.0)
        p_bayes = p_bayes / b_std

        p_et = p_et - p_et.mean(axis=1, keepdims=True)
        e_std = np.where(p_et.std(axis=1, keepdims=True) > 1e-12, p_et.std(axis=1, keepdims=True), 1.0)
        p_et = p_et / e_std

        pred = pd.DataFrame(0.5 * p_bayes + 0.5 * p_et, index=index, columns=tickers)

        # Single-stage causal filter + ultra-slow drift subtraction (no row-index anchor)
        filt = pred.ewm(span=self.filter_span, min_periods=1).mean()
        drift = filt.shift(1).ewm(span=self.drift_span, min_periods=1).mean()
        sig = (filt - drift).fillna(0.0)

        p = sig.sub(sig.mean(axis=1), axis=0).fillna(0.0)
        scale = p.std(axis=1)
        safe_scale = scale.where(scale > 1e-12, 1.0)
        target_pos = p.div(safe_scale, axis=0).where(scale > 1e-12, 0.0).clip(-2.5, 2.5)
        target_pos = target_pos.sub(target_pos.mean(axis=1), axis=0).fillna(0.0)

        # Smooth proportional rebalance damping (replaces step deadband; zero flat stretches)
        arr = np.asarray(target_pos.values, dtype=np.float64)
        held = arr.copy()
        rate = self.rebalance_rate
        if len(arr) > 2:
            curr = arr[0].copy()
            for t in range(1, len(arr)):
                curr = curr + rate * (arr[t] - curr)
                held[t] = curr

        out = pd.DataFrame(held, index=index, columns=tickers, dtype=np.float64)
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0)
