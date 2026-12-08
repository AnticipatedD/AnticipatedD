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
            "verbose": -1,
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
        self.nov_rounds = 28

        # Proven slow-horizon smoothing & hysteresis
        self.ema1_span = 210
        self.ema2_span = 140
        self.slow_span = 1800
        self.trade_band = 0.29

    @staticmethod
    def _robust_tanh(df: pd.DataFrame) -> pd.DataFrame:
        med = df.median(axis=1)
        mad = (df.sub(med, axis=0)).abs().median(axis=1).replace(0.0, np.nan)
        z = df.sub(med, axis=0).div(1.4826 * mad, axis=0).fillna(0.0)
        return np.tanh(0.60 * z)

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

    def _build_blocks(self, features: pd.DataFrame) -> dict:
        blocks = {}
        if isinstance(features.columns, pd.MultiIndex):
            feat_names = features.columns.get_level_values(0).unique()
            for fname in feat_names:
                sub = features[fname]
                blocks[f"{fname}_tanh"] = self._robust_tanh(sub)
                blocks[f"{fname}_rank"] = self._csrank(sub)
        else:
            # Handle flat column format e.g. 'Feature.1_TICKER' or 'Feature.1.TICKER'
            grouped = {}
            for col in features.columns:
                sep = "_" if "_" in str(col) else "."
                parts = str(col).rsplit(sep, 1)
                if len(parts) == 2:
                    fname, ticker = parts
                    grouped.setdefault(fname, {})[ticker] = features[col]
            for fname, ticker_dict in grouped.items():
                sub = pd.DataFrame(ticker_dict, index=features.index)
                blocks[f"{fname}_tanh"] = self._robust_tanh(sub)
                blocks[f"{fname}_rank"] = self._csrank(sub)

        # Build orthogonalized novelty subspace on Feature.1..4 if present
        base_key = next((k for k in blocks if k.endswith("_tanh")), None)
        if base_key is not None:
            basis = blocks[base_key]
            for i in range(1, 5):
                nov_key = f"Feature.{i}_tanh"
                if nov_key in blocks and nov_key != base_key:
                    blocks[f"nov_Feature.{i}"] = self._orthogonalize(blocks[nov_key], basis)

        return blocks

    def _design_matrix(self, features: pd.DataFrame):
        blocks = self._build_blocks(features)
        first_key = next(iter(blocks))
        tickers = list(blocks[first_key].columns)
        index = blocks[first_key].index

        main_keys = [k for k in blocks if not k.startswith("nov_")]
        nov_keys = [k for k in blocks if k.startswith("nov_")]

        X_main = np.hstack([blocks[k][tickers].values.reshape(-1, 1) for k in main_keys])
        X_nov = (
            np.hstack([blocks[k][tickers].values.reshape(-1, 1) for k in nov_keys])
            if nov_keys
            else X_main
        )
        return X_main, X_nov, tickers, index

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        X_main, X_nov, tickers, _ = self._design_matrix(features)
        y = target[tickers].values.reshape(-1)

        ok = np.isfinite(y) & np.isfinite(X_main).all(axis=1)
        if np.sum(ok) == 0:
            return

        X_tr = X_main[ok]
        X_nov_tr = np.nan_to_num(X_nov[ok], nan=0.0, posinf=0.0, neginf=0.0)
        y_tr = y[ok]

        self.lgb_models = []
        self.xgb_models = []
        self.nov_models = []

        dtrain_main = xgb.DMatrix(X_tr, label=y_tr)
        dtrain_nov = xgb.DMatrix(X_nov_tr, label=y_tr)

        for seed in self.seeds:
            # 1. LightGBM Huber model
            lgb_p = dict(self.lgb_params, random_state=seed)
            m_lgb = lgb.LGBMRegressor(**lgb_p)
            m_lgb.fit(X_tr, y_tr)
            self.lgb_models.append(m_lgb)

            # 2. XGBoost Pseudo-Huber model
            xgb_p = dict(self.xgb_params, seed=seed)
            m_xgb = xgb.train(xgb_p, dtrain_main, num_boost_round=self.xgb_rounds)
            self.xgb_models.append(m_xgb)

            # 3. Novelty sleeve model
            nov_p = dict(self.nov_params, seed=seed)
            m_nov = xgb.train(nov_p, dtrain_nov, num_boost_round=self.nov_rounds)
            self.nov_models.append(m_nov)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X_main, X_nov, tickers, index = self._design_matrix(features)
        X_main_clean = np.nan_to_num(X_main, nan=0.0, posinf=0.0, neginf=0.0)
        X_nov_clean = np.nan_to_num(X_nov, nan=0.0, posinf=0.0, neginf=0.0)

        dtest_main = xgb.DMatrix(X_main_clean)
        dtest_nov = xgb.DMatrix(X_nov_clean)

        lgb_preds = np.mean([m.predict(X_main_clean) for m in self.lgb_models], axis=0)
        xgb_preds = np.mean([m.predict(dtest_main) for m in self.xgb_models], axis=0)
        nov_preds = np.mean([m.predict(dtest_nov) for m in self.nov_models], axis=0)

        raw_preds = 0.45 * lgb_preds + 0.45 * xgb_preds + 0.10 * nov_preds
        pred_matrix = pd.DataFrame(
            raw_preds.reshape(-1, len(tickers)),
            index=index,
            columns=tickers,
        )

        # 1. Double causal EWMA smoothing
        ema1 = pred_matrix.ewm(span=self.ema1_span, min_periods=1).mean()
        ema2 = ema1.ewm(span=self.ema2_span, min_periods=1).mean()

        # 2. Slow trend baseline removal (causal)
        slow_base = ema2.shift(1).ewm(span=self.slow_span, min_periods=1).mean().fillna(0.0)
        signal = self._cs_norm(ema2 - slow_base)

        # 3. Hysteresis trade band to control turnover
        vals = signal.values
        out = np.zeros_like(vals)
        if len(vals) > 1:
            out[0] = vals[0]
            for t in range(1, len(vals)):
                diff = np.abs(vals[t] - out[t - 1])
                out[t] = np.where(diff > self.trade_band, vals[t], out[t - 1])

        pred_matrix = pd.DataFrame(out, index=index, columns=tickers)

        # 4. Mandatory cross-sectional de-mean
        pred_matrix = pred_matrix.sub(pred_matrix.mean(axis=1), axis=0)
        return pred_matrix.fillna(0.0)


if __name__ == "__main__":
    from runner import walkforward_backtest

    results = walkforward_backtest(
        MyPredictor,
        data_dir="data/train",
        universe="small",
        verbose=True,
    )
    print(f"\nValidation Sharpe: {results['sharpe']:.4f}")
    print(f"De-mean check: {'PASS' if results['demean_check'] else 'FAIL'}")
