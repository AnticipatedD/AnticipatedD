import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from predictor import Predictor

warnings.filterwarnings("ignore")


class MyPredictor(Predictor):
    def __init__(self):
        self.lgb_models = []
        self.xgb_models = []
        self.nov_models = []
        self.seeds = [31, 89, 173]

        self.lgb_params = {
            "objective": "huber",
            "alpha": 0.035,
            "boosting_type": "gbdt",
            "num_leaves": 5,
            "max_depth": 2,
            "learning_rate": 0.035,
            "subsample": 0.08,
            "subsample_freq": 1.0,
            "colsample_bytree": 0.08,
            "min_child_samples": 788,
            "reg_alpha": 1.12,
            "reg_lambda": 5.0,
            "n_estimators": 40,
            "n_jobs": 4,
            "verbose": 0,
        }

        self.xgb_params = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 0.015,
            "max_depth": 2,
            "eta": 0.033,
            "subsample": 0.09,
            "colsample_bytree": 0.09,
            "min_child_weight": 779,
            "reg_lambda": 22.0,
            "reg_alpha": 1.0,
            "verbosity": 0,
            "nthread": 4,
        }
        self.xgb_rounds = 50

        # Novelty sleeve on Feature.1..4 orthogonal subspace using same [31, 89, 173] seeds
        self.nov_params = {
            "objective": "reg:pseudohubererror",
            "huber_slope": 0.018,
            "max_depth": 2,
            "eta": 0.05,
            "subsample": 0.10,
            "colsample_bytree": 0.15,
            "min_child_weight": 780,
            "reg_lambda": 35.0,
            "reg_alpha": 1.5,
            "verbosity": 0,
            "nthread": 4,
        }
        self.nov_rounds = 24

        # Proven slow-horizon smoothing & hysteresis from your 0.0105 / 0.2405 run
        self.ema1_span = 210
        self.ema2_span = 140
        self.slow_span = 1800
        self.trade_band = 0.25

    @staticmethod
    def _robust_tanh(df: pd.DataFrame) -> pd.DataFrame:
        med = df.median(axis=1)
        mad = (df.sub(med, axis=0)).abs().median(axis=1).replace(0.0, np.nan)
        z = df.sub(med, axis=0).div(1.4826 * mad, axis=0).fillna(0.0)
        return np.tanh(0.72 * z)

    @staticmethod
    def _csrank(df: pd.DataFrame) -> pd.DataFrame:
        r = df.rank(axis=1, method="average")
        n = df.notna().sum(axis=1).values.reshape(-1, 1)
        return (r - 0.5 * (n + 1.0)) / (0.5 * np.maximum(n - 1.0, 1.0))

    @staticmethod
    def _orthogonalize(target_df: pd.DataFrame, basis_df: pd.DataFrame) -> pd.DataFrame:
        num = (target_df * basis_df).sum(axis=1)
        den = (basis_df * basis_df).sum(axis=1).replace(0.0, np.nan)
        beta = (num / den).fillna(0.0)
        return target_df.sub(basis_df.mul(beta, axis=0), axis=0)

    @staticmethod
    def _cs_norm(df: pd.DataFrame) -> pd.DataFrame:
        p = df.sub(df.mean(axis=1), axis=0).fillna(0.0)
        scale = p.std(axis=1).replace(0.0, np.nan)
        return p.div(scale, axis=0).fillna(0.0)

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
