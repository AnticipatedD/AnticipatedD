# /// script
# dependencies = [
#   "numpy",
#   "pandas",
#   "scikit-learn",
# ]
# ///

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

try:
    from predictor import Predictor
except ImportError:
    class Predictor:
        def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
            raise NotImplementedError

        def predict(self, features: pd.DataFrame) -> pd.DataFrame:
            raise NotImplementedError


class MyPredictor(Predictor):
    def __init__(
        self,
        alpha: float = 10.0,
        ema_halflife: float = 22.0,
        fast_blend: float = 0.30,
        trade_band: float = 0.015,
    ):
        self.alpha = alpha
        self.ema_halflife = ema_halflife
        self.fast_blend = fast_blend
        self.trade_band = trade_band
        self.model = Ridge(alpha=self.alpha)
        self.feature_cols = None
        self._ema_state = None
        self._prev_weights = None
        self._last_timestamp = None

    def _prepare(self, features: pd.DataFrame) -> pd.DataFrame:
        # 1. Fast horizon: cross-sectional percentile rank centered at 0.0
        fast_rank = features.T.groupby(level=0).rank(pct=True).T - 0.5

        # 2. Longer causal lookbacks (5-day & 20-day rolling means) to stabilize inputs
        med_rank = fast_rank.rolling(window=5, min_periods=1).mean()
        slow_rank = fast_rank.rolling(window=20, min_periods=1).mean()

        # Blend fast and slow feature horizons without duplicating columns
        blended_features = (
            0.60 * fast_rank
            + 0.25 * med_rank
            + 0.15 * slow_rank
        )
        return blended_features.stack(level=1, future_stack=True)

    def _apply_causal_ema(self, raw_pred: pd.DataFrame) -> pd.DataFrame:
        if self.ema_halflife <= 0:
            return raw_pred

        # Batch mode: full time-series window passed at once
        if len(raw_pred) > 1:
            return raw_pred.ewm(halflife=self.ema_halflife, axis=0).mean()

        # Streaming mode: single timestamp passed sequentially
        current_ts = raw_pred.index[0]
        decay = 0.5 ** (1.0 / self.ema_halflife)
        if self._ema_state is None or (
            self._last_timestamp is not None and current_ts <= self._last_timestamp
        ):
            self._ema_state = raw_pred.iloc[0].copy()
        else:
            aligned_prev = self._ema_state.reindex(raw_pred.columns).fillna(raw_pred.iloc[0])
            self._ema_state = decay * aligned_prev + (1.0 - decay) * raw_pred.iloc[0]

        self._last_timestamp = current_ts
        return pd.DataFrame([self._ema_state.values], index=raw_pred.index, columns=raw_pred.columns)

    def _apply_hysteresis_band(self, target_weights: pd.DataFrame) -> pd.DataFrame:
        if self.trade_band <= 0:
            return target_weights

        # Batch mode
        if len(target_weights) > 1:
            out = target_weights.copy().values
            for t in range(1, out.shape[0]):
                diff = np.abs(out[t] - out[t - 1])
                mask = diff < self.trade_band
                out[t, mask] = out[t - 1, mask]
            return pd.DataFrame(out, index=target_weights.index, columns=target_weights.columns)

        # Streaming mode
        cur = target_weights.iloc[0].copy()
        if self._prev_weights is None:
            self._prev_weights = cur
            return target_weights

        prev = self._prev_weights.reindex(cur.index).fillna(cur)
        hold_mask = (cur - prev).abs() < self.trade_band
        cur[hold_mask] = prev[hold_mask]
        self._prev_weights = cur
        return pd.DataFrame([cur.values], index=target_weights.index, columns=target_weights.columns)

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        self._ema_state = None
        self._prev_weights = None
        self._last_timestamp = None

        X = self._prepare(features)
        self.feature_cols = X.columns.tolist()

        # Cross-sectionally rank target per timestamp so outliers do not distort Ridge weights
        ranked_target = target.rank(axis=1, pct=True) - 0.5
        y = ranked_target.stack(future_stack=True).dropna()
        X, y = X.align(y, join="inner", axis=0)

        self.model = Ridge(alpha=self.alpha)
        self.model.fit(X.fillna(0.0), y)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        tickers = features.columns.get_level_values(1).unique()
        if len(features) == 0 or self.feature_cols is None:
            return pd.DataFrame(0.0, index=features.index, columns=tickers)

        X = self._prepare(features).reindex(columns=self.feature_cols).fillna(0.0)
        raw_preds = self.model.predict(X)

        alpha_fast = pd.Series(raw_preds, index=X.index).unstack(level=1)
        alpha_fast = alpha_fast.reindex(index=features.index, columns=tickers).fillna(0.0)

        # 1. Causal exponential moving average per asset
        alpha_slow = self._apply_causal_ema(alpha_fast)

        # 2. Combine fast & slow horizons
        alpha_combined = (
            self.fast_blend * alpha_fast + (1.0 - self.fast_blend) * alpha_slow
        )

        # 3. Cross-sectional rank + L1 normalization to stabilize leverage
        ranked = alpha_combined.rank(axis=1, pct=True) - 0.5
        denom = ranked.abs().sum(axis=1).replace(0.0, np.nan)
        weights = ranked.div(denom, axis=0).fillna(0.0)

        # 4. Suppress tiny noisy rebalancing trades via hysteresis band
        weights = self._apply_hysteresis_band(weights)

        # 5. Final strict cross-sectional de-mean per timestamp
        pred = weights.sub(weights.mean(axis=1), axis=0).fillna(0.0)
        return pred
