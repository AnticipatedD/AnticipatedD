# /// script
# dependencies = [
#   "scikit-learn>=1.3.0",
# ]
# ///

import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from data_loader import list_periods
from predictor import Predictor
from walkforward import walkforward_backtest

warnings.filterwarnings("ignore")


class RidgeCrossSectionalPredictor(Predictor):
    """Low-capacity Ridge model on contemporaneous cross-sectional ranks,
    with causal EWMA smoothing and static tilt removal.
    """

    def __init__(self):
        self.model = Ridge(alpha=5.0, fit_intercept=False, random_state=42)
        self.span = 120
        self.feature_cols = None

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        """Cross-sectional rank normalized to [-1, 1], NaN-aware per row."""
        r = df.rank(axis=1)
        n = df.notna().sum(axis=1).values.reshape(-1, 1)
        return (r - 0.5 * (n + 1)) / (0.5 * np.maximum(n - 1, 1))

    def _build_blocks(self, features: pd.DataFrame) -> dict[str, pd.DataFrame]:
        """Construct contemporaneous cross-sectional feature blocks (no rolling windows)."""
        g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
        return {
            "a": self._csrank(g[6]),
            "m": self._csrank(g[1]),
            "p": self._csrank(g[1] - g[2]),
            "q": self._csrank(g[3] - g[4]),
            "r": self._csrank(g[1] - g[3]),
            "s": self._csrank(g[5]),
        }

    def _design_matrix(self, features: pd.DataFrame):
        blocks = self._build_blocks(features)
        first_key = next(iter(blocks))
        tickers = list(blocks[first_key].columns)
        index = blocks[first_key].index

        # Row-major flatten: (T * J, n_blocks)
        X = np.hstack([blocks[k][tickers].values.reshape(-1, 1) for k in blocks])
        return X, tickers, index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X, tickers, _ = self._design_matrix(features)
        # Align target columns strictly to ticker order
        y = target[tickers].values.reshape(-1)

        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        if np.sum(ok) > 0:
            self.model.fit(X[ok], y[ok])

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X, tickers, index = self._design_matrix(features)
        X_clean = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        raw_preds = self.model.predict(X_clean)
        pred_matrix = pd.DataFrame(
            raw_preds.reshape(-1, len(tickers)),
            index=index,
            columns=tickers,
        )

        # 1. Causal EWMA smoothing to control 5 bps turnover cost
        pred_matrix = pred_matrix.ewm(span=self.span, min_periods=1).mean()

        # 2. Causal static per-instrument tilt removal (shift(1) prevents look-ahead)
        expanding_mean = pred_matrix.shift(1).expanding(min_periods=1).mean()
        pred_matrix = (pred_matrix - expanding_mean).fillna(0.0)

        # 3. Mandatory cross-sectional de-mean
        pred_matrix = pred_matrix.sub(pred_matrix.mean(axis=1), axis=0)
        return pred_matrix.fillna(0.0)


if __name__ == "__main__":
    results = walkforward_backtest(
        RidgeCrossSectionalPredictor,
        data_dir="data/train",
        universe="small",
        verbose=True,
    )
    print(f"\nValidation Sharpe: {results['sharpe']:.4f}")
    print(f"De-mean check: {'PASS' if results['demean_check'] else 'FAIL'}")
