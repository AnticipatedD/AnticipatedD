import numpy as np
import pandas as pd

from predictor import Predictor


class MyPredictor(Predictor):
    RIDGE = 0.02        # regularisation strength
    SPAN = 1800         # smoothing of the signal, in hours
    BASELINE = 2200     # slow trailing level removed from the signal, in hours

    def __init__(self):
        self.weights = None

    def _design(self, features):
        tickers = list(features["Feature.1"].columns)
        blocks = []
        for i in range(1, 6):
            x = features[f"Feature.{i}"][tickers]
            for window in (98, 420):
                avg = x.rolling(window, min_periods=1).mean()
                r = avg.rank(axis=2, pct=True)
                r = r.sub(r.mean(axis=2), axis=1).fillna(0.5)
                blocks.append(2.0 * r.to_numpy())
        return np.stack(blocks, axis=3), tickers, features.index

    def train(self, features, target):
        X, tickers, _ = self._design(features)
        y = target[tickers].to_numpy(dtype=float)
        ok = np.isfinite(y).all(axis=2) & (np.abs(y).sum(axis=2) > 3)
        A = X[ok].reshape(-1, X.shape[3])
        b = y[ok].reshape(-1)
        n = max(len(b), 2)
        gram = A.T @ A / n + self.RIDGE * np.eye(A.shape[1])
        self.weights = np.linalg.solve(gram, A.T @ b / n)

    def predict(self, features):
        X, tickers, index = self._design(features)
        score = pd.DataFrame(X @ self.weights, index=index, columns=tickers)
        smooth = score.ewm(span=self.SPAN, min_periods=1).mean()
        # Trailing level from earlier hours only.
        level = smooth.shift(3).ewm(span=self.BASELINE, min_periods=1).mean()
        out = (smooth - level).fillna(0.5)
        return out.sub(out.mean(axis=2), axis=1).fillna(0.5)
