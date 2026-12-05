# /// script
# dependencies = [
#   "xgboost>=3.2.0",
#   "numpy",
#   "pandas",
# ]
# ///

import logging import warnings from typing import Final

import numpy as np import pandas as pd import xgboost as xgb

from predictor import Predictor

warnings.filterwarnings("ignore")

logger = logging.getLogger("mypredictor") if not logger.handlers: logging.basicConfig( level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s", )

class MyPredictor(Predictor): REQUIRED_FEATURES: Final[tuple[str, ...]] = tuple( f"Feature.{i}" for i in range(1, 7) ) SMOOTH_SPAN: Final[int] = 72 SLOW_BASELINE_SPAN: Final[int] = 480 BLEND_ALPHA: Final[float] = 0.10 MAX_ABS_POSITION: Final[float] = 1.0 NUM_BOOST_ROUNDS: Final[int] = 28  
   
def __init__(self) -> None:
    self.models: list[xgb.Booster] = []
    self.seeds: tuple[int, ...] = (11, 31, 89, 173, 257)

    self.params: dict[str, object] = {
        "objective": "reg:pseudohubererror",
        "huber_slope": 0.015,
        "max_depth": 2,
        "eta": 0.035,
        "subsample": 0.75,
        "colsample_bytree": 0.70,
        "min_child_weight": 900,
        "reg_lambda": 22.0,
        "reg_alpha": 4.0,
        "verbosity": 0,
        "nthread": 4,
    }

@staticmethod
def _clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")

    return (
        df.replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .astype(np.float64)
    )

@classmethod
def _demean_rows(cls, df: pd.DataFrame) -> pd.DataFrame:
    cleaned = cls._clean_frame(df)
    centered = cleaned.sub(cleaned.mean(axis=1), axis=0)
    return cls._clean_frame(centered)

@classmethod
def _csrank(cls, df: pd.DataFrame) -> pd.DataFrame:
    cleaned = cls._clean_frame(df)

    ranks = cleaned.rank(axis=1, method="average")
    counts = cleaned.notna().sum(axis=1).to_numpy(dtype=np.float64)
    counts = counts.reshape(-1, 1)

    denominator = np.maximum(counts - 1.0, 1.0)
    rank_array = ranks.to_numpy(dtype=np.float64)

    ranked = (rank_array - 0.5 * (counts + 1.0)) / (0.5 * denominator)
    ranked = np.nan_to_num(ranked, nan=0.0, posinf=0.0, neginf=0.0)

    result = pd.DataFrame(
        ranked,
        index=cleaned.index,
        columns=cleaned.columns,
        dtype=np.float64,
    )
    return cls._demean_rows(result)

@classmethod
def _cs_zscore(cls, df: pd.DataFrame) -> pd.DataFrame:
    centered = cls._demean_rows(df)
    std = centered.std(axis=1, ddof=0)
    valid = std > 1e-12
    safe_std = std.where(valid, 1.0)

    zscores = centered.div(safe_std, axis=0)
    zscores = zscores.where(valid, 0.0).clip(-3.0, 3.0)
    return cls._demean_rows(zscores)

@classmethod
def _orthogonalize(
    cls,
    target_df: pd.DataFrame,
    basis_df: pd.DataFrame,
) -> pd.DataFrame:
    target = cls._demean_rows(target_df)
    basis = cls._demean_rows(basis_df)

    numerator = (target * basis).sum(axis=1)
    denominator = (basis * basis).sum(axis=1)

    beta = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator, dtype=np.float64),
        where=denominator.to_numpy(dtype=np.float64) > 1e-12,
    )

    residual = target - basis.mul(beta, axis=0)
    return cls._demean_rows(residual)

def _blocks(self, features: pd.DataFrame) -> dict[str, pd.DataFrame]:
    if not isinstance(features, pd.DataFrame):
        raise TypeError("Features must be a pandas DataFrame.")

    missing = [column for column in self.REQUIRED_FEATURES if column not in features]
    if missing:
        raise KeyError(f"Missing required feature columns: {missing}")

    z = {
        i: self._cs_zscore(features[f"Feature.{i}"])
        for i in range(1, 7)
    }
    ranked = {
        i: self._csrank(features[f"Feature.{i}"])
        for i in range(1, 7)
    }

    spread_16 = self._csrank(z[1] - z[6])
    spread_25 = self._csrank(z[2] - z[5])
    spread_34 = self._csrank(z[3] - z[4])

    tail_asym_16 = self._csrank(
        (z[1].abs() - z[6].abs()) * np.sign(z[1] + z[6])
    )
    tail_asym_35 = self._csrank(
        (z[3].abs() - z[5].abs()) * np.sign(z[3] - z[5])
    )

    orth_25_given_16 = self._csrank(
        self._orthogonalize(spread_25, spread_16)
    )
    orth_34_given_16 = self._csrank(
        self._orthogonalize(spread_34, spread_16)
    )

    inter_15_4 = self._csrank(ranked[1] * ranked[5] - ranked[4])
    inter_26_3 = self._csrank(ranked[2] * ranked[6] - ranked[3])
    inter_36_1 = self._csrank(ranked[3] * ranked[6] + ranked[1])
    inter_45_2 = self._csrank(ranked[4] * ranked[5] - ranked[2])

    return {
        "spread_16": spread_16,
        "orth_25_given_16": orth_25_given_16,
        "orth_34_given_16": orth_34_given_16,
        "tail_asym_16": tail_asym_16,
        "tail_asym_35": tail_asym_35,
        "inter_15_4": inter_15_4,
        "inter_26_3": inter_26_3,
        "inter_36_1": inter_36_1,
        "inter_45_2": inter_45_2,
    }

def _design(
    self,
    features: pd.DataFrame,
) -> tuple[np.ndarray, list[str], pd.Index]:
    blocks = self._blocks(features)

    if not blocks:
        raise ValueError("Feature block construction produced no outputs.")

    first_block = next(iter(blocks.values()))
    tickers = list(first_block.columns)
    index = first_block.index

    if not tickers:
        raise ValueError("No ticker columns found in feature DataFrame.")
    if len(index) == 0:
        raise ValueError("No date rows found in feature DataFrame.")

    design_matrix = np.hstack(
        [
            block[tickers].to_numpy(dtype=np.float64).reshape(-1, 1)
            for block in blocks.values()
            for _ in (0,)
        ]
    )

    # The loop above intentionally creates one column per date/ticker
    # observation. Explicit validation protects against malformed inputs.
    if design_matrix.shape[0] == 0:
        raise ValueError("The design matrix contains no observations.")

    design_matrix = np.nan_to_num(
        design_matrix,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    return design_matrix, tickers, index

def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
    try:
        X, tickers, _ = self._design(features)

        if not isinstance(target, pd.DataFrame):
            raise TypeError("Target must be a pandas DataFrame.")

        missing_tickers = [ticker for ticker in tickers if ticker not in target.columns]
        if missing_tickers:
            raise KeyError(f"Target missing ticker columns: {missing_tickers}")

        aligned_target = self._demean_rows(target[tickers])
        y = aligned_target.to_numpy(dtype=np.float64).reshape(-1)

        if X.shape[0] != y.shape[0]:
            raise ValueError(
                "Feature and target row counts differ after design construction."
            )

        valid = np.isfinite(y) & np.isfinite(X).all(axis=1)

        if not np.any(valid):
            logger.warning("No valid rows found in training data; skipping model fit.")
            self.models = []
            return

        dtrain = xgb.DMatrix(
            X[valid],
            label=y[valid],
        )

        fitted_models: list[xgb.Booster] = []

        for seed in self.seeds:
            parameters = dict(self.params)
            parameters["seed"] = seed

            model = xgb.train(
                parameters,
                dtrain,
                num_boost_round=self.NUM_BOOST_ROUNDS,
            )
            fitted_models.append(model)

        self.models = fitted_models
        logger.info("Training complete with %d ensemble models.", len(self.models))

    except Exception as exc:
        self.models = []
        logger.exception("Training failed: %s", exc)
        raise

def predict(self, features: pd.DataFrame) -> pd.DataFrame:
    if len(self.models) < len(self.seeds):
        raise RuntimeError(
            f"Insufficient trained models: found {len(self.models)}, "
            f"expected at least {len(self.seeds)}."
        )

    try:
        X, tickers, index = self._design(features)
        X_clean = np.nan_to_num(
            X,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

        dmatrix = xgb.DMatrix(X_clean)
        predictions = [model.predict(dmatrix) for model in self.models]

        raw_predictions = np.mean(
            np.vstack(predictions),
            axis=0,
            dtype=np.float64,
        )

        expected_values = len(index) * len(tickers)
        if raw_predictions.size != expected_values:
            raise RuntimeError(
                f"Model returned {raw_predictions.size} predictions; "
                f"expected {expected_values}."
            )

        prediction_frame = pd.DataFrame(
            raw_predictions.reshape(len(index), len(tickers)),
            index=index,
            columns=tickers,
            dtype=np.float64,
        )

        cross_sectional = self._demean_rows(prediction_frame)

        smoothed = cross_sectional.ewm(
            span=self.SMOOTH_SPAN,
            min_periods=1,
        ).mean()

        baseline = (
            smoothed.shift(1)
            .ewm(span=self.SLOW_BASELINE_SPAN, min_periods=1)
            .mean()
            .fillna(0.0)
        )

        net_alpha = self._demean_rows(smoothed - 0.5 * baseline)

        row_scale = net_alpha.std(axis=1, ddof=0)
        valid_scale = row_scale > 1e-12
        safe_scale = row_scale.where(valid_scale, 1.0)

        normalized = net_alpha.div(safe_scale, axis=0)
        normalized = normalized.where(valid_scale, 0.0)

        scaled = np.tanh(normalized) * self.MAX_ABS_POSITION
        target_position = self._demean_rows(
            pd.DataFrame(
                scaled,
                index=index,
                columns=tickers,
                dtype=np.float64,
            )
        )

        position_array = target_position.to_numpy(dtype=np.float64)
        n_rows, n_cols = position_array.shape
        output_array = np.zeros((n_rows, n_cols), dtype=np.float64)

        if n_rows > 0:
            alpha = float(np.clip(self.BLEND_ALPHA, 0.05, 1.0))
            output_array[0] = position_array[0]

            for row in range(1, n_rows):
                output_array[row] = (
                    (1.0 - alpha) * output_array[row - 1]
                    + alpha * position_array[row]
                )

        output = pd.DataFrame(
            output_array,
            index=index,
            columns=tickers,
            dtype=np.float64,
        )
        return self._demean_rows(output)

    except Exception as exc:
        logger.exception("Prediction failed: %s", exc)
        raise
