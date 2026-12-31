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
    def __init__(self, alpha: float = 10.0):
        self.alpha = alpha
        self.model = Ridge(alpha=self.alpha)
        self.feature_cols = None

    def _prepare(self, features: pd.DataFrame) -> pd.DataFrame:
        # Cross-sectional percentile rank centered at 0.0 per feature at each timestamp
        ranked = features.T.groupby(level=0).rank(pct=True).T - 0.5
        stacked = ranked.stack(level=1, future_stack=True)
        return stacked

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X = self._prepare(features)
        self.feature_cols = X.columns.tolist()

        y = target.stack(future_stack=True).dropna()
        X, y = X.align(y, join="inner", axis=0)

        self.model = Ridge(alpha=self.alpha)
        self.model.fit(X.fillna(0.0), y)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        tickers = features.columns.get_level_values(1).unique()
        if len(features) == 0 or self.feature_cols is None:
            return pd.DataFrame(0.0, index=features.index, columns=tickers)

        X = self._prepare(features).reindex(columns=self.feature_cols).fillna(0.0)
        raw_preds = self.model.predict(X)

        pred = pd.Series(raw_preds, index=X.index).unstack(level=1)
        pred = pred.reindex(index=features.index, columns=tickers).fillna(0.0)

        # Mandatory cross-sectional de-meaning per timestamp
        pred = pred.sub(pred.mean(axis=1), axis=0).fillna(0.0)
        return pred
