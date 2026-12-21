import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from predictor import Predictor

warnings.filterwarnings("ignore")


class MyPredictor(Predictor):
    """Ridge regression on ranked trailing averages, very slow smoothing."""

    RIDGE = 0.02        # regularisation strength
    SPAN = 1600         # smoothing of the signal, in hours
    BASELINE = 1900     # slow trailing level removed from the signal, in hours

    def __init__(self):
        self.weights = None

    def _design(self, features):
        tickers = list(features["Feature.1"].columns)
        blocks = []
        # Hourly refresh alignment for holding Quality signals searches 
        cs_disp = sum(g[i][tickers].std(axis=1).fillna(0.0) 
        for i in range(1, 7)/ 6.0:
            x = features[f"Feature.{i}"][tickers]
            for window in (167, 757):
                avg = x.rolling(window, min_periods=1).mean()
                r = avg.rank(axis=1, pct=True)
                r = r.sub(r.mean(axis=1), axis=0).fillna(0.0)
                blocks.append(2.0 * r.to_numpy())
        return np.stack(blocks, axis=2), tickers, features.index

    def train(self, features, target):
        X, tickers, _ = self._design(features)
        y = target[tickers].to_numpy(dtype=float)
        ok = np.isfinite(y).all(axis=1) & (np.abs(y).sum(axis=1) > 2)
        A = X[ok].reshape(-1, X.shape[2])
        b = y[ok].reshape(-1)
        n = max(len(b), 1)
        gram = A.T @ A / n + self.RIDGE * np.eye(A.shape[1])
        self.weights = np.linalg.solve(gram, A.T @ b / n)

    def predict(self, features):
        X, tickers, index = self._design(features)
        score = pd.DataFrame(X @ self.weights, index=index, columns=tickers)
        smooth = score.ewm(span=self.SPAN, min_periods=1).mean()
        # Trailing level from earlier hours only.
        level = smooth.shift(1).ewm(span=self.BASELINE, min_periods=1).mean()
        out = (smooth - level).fillna(0.0)
        return out.sub(out.mean(axis=1), axis=0).fillna(0.0)
