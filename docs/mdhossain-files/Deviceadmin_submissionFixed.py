
import numpy as np
import pandas as pd

from predictor import Predictor


class MyPredictor(Predictor):
    RIDGE = 0.02
    SPAN = 1800
    BASELINE = 2200

    def __init__(self):
        self.weights = None
        self.tickers = None
        self.feature_count = None

    def _design(self, features):
        tickers = list(features["Feature.1"].columns)
        blocks = []

        for i in range(1, 6):
            x = features[f"Feature.{i}"].reindex(columns=tickers)

            for window in (98, 420):
                avg = x.rolling(
                    window=window,
                    min_periods=1
                ).mean()

                # Rank across assets for each timestamp.
                ranked = avg.rank(
                    axis=1,
                    pct=True
                )

                # Cross-sectional centering.
                ranked = ranked.sub(
                    ranked.mean(axis=1),
                    axis=0
                )

                blocks.append(
                    2.0 * ranked.fillna(0.0).to_numpy(dtype=float)
                )

        # Each block is (time, ticker).
        # Final design is (time, ticker, feature).
        X = np.stack(blocks, axis=2)

        X = np.nan_to_num(
            X,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )

        return X, tickers, features.index

    def train(self, features, target):
        X, tickers, _ = self._design(features)

        y_frame = target.reindex(
            index=features.index,
            columns=tickers
        )

        y = y_frame.to_numpy(dtype=float)

        if y.shape != X.shape[:2]:
            raise ValueError(
                "Target shape does not match feature timestamp and ticker dimensions."
            )

        # Keep valid timestamp/ticker observations.
        valid = (
            np.isfinite(y) &
            np.isfinite(X).all(axis=2)
        )

        A = X[valid]
        b = y[valid]

        if len(b) < 2:
            raise ValueError(
                "Insufficient valid observations for Ridge training."
            )

        # Remove extreme target values while preserving the target direction.
        lower, upper = np.nanquantile(b, [0.01, 0.99])
        b = np.clip(b, lower, upper)

        # Standard Ridge closed-form solution.
        n = float(len(b))

        gram = (A.T @ A) / n
        gram += self.RIDGE * np.eye(A.shape[1])

        rhs = (A.T @ b) / n

        try:
            self.weights = np.linalg.solve(gram, rhs)
        except np.linalg.LinAlgError:
            self.weights = np.linalg.lstsq(
                gram,
                rhs,
                rcond=None
            )[0]

        self.tickers = tickers
        self.feature_count = X.shape[2]

        return self

    def predict(self, features):
        if self.weights is None:
            raise ValueError("Model has not been trained.")

        X, tickers, index = self._design(features)

        if X.shape[2] != self.feature_count:
            raise ValueError("Prediction feature count differs from training.")

        # Linear prediction for every timestamp and ticker.
        raw_score = np.einsum(
            "tnf,f->tn",
            X,
            self.weights
        )

        score = pd.DataFrame(
            raw_score,
            index=index,
            columns=tickers
        )

        # Long-horizon signal smoothing.
        smooth = score.ewm(
            span=self.SPAN,
            min_periods=1,
            adjust=False
        ).mean()

        # Remove the trailing baseline using historical observations.
        level = smooth.shift(3).ewm(
            span=self.BASELINE,
            min_periods=1,
            adjust=False
        ).mean()

        out = smooth - level

        # Cross-sectional demeaning at every timestamp.
        out = out.sub(
            out.mean(axis=1),
            axis=0
        )

        return out.replace(
            [np.inf, -np.inf],
            np.nan
        ).fillna(0.0)
