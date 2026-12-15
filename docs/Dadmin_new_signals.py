from pathlib import Path
import numpy as np
import pandas as pd

from data_loader import list_periods, load_period
from runner import load_predictor_class_from_file
from walkforward import compute_val_rows, ic_dispersion_corr


def run_local_diagnostics(
    submission_path: str,
    data_dir: str = "data/train",
    universe: str = "small",
    archive_dir: str = "local_legacy_pot",
    save_to_pot: bool = False,
    transaction_cost: float = 0.0005,
) -> dict:
    """
    Runs full walk-forward validation across all periods, computes gross vs. net
    Sharpe + all gauge-fixed metrics, and checks novelty against locally saved
    previous submissions.
    """
    predictor_cls = load_predictor_class_from_file(submission_path)
    periods = list_periods(data_dir, universe)
    gauge_dir = Path(data_dir) / "gauge"

    all_gross_pnl = []
    all_net_pnl = []
    all_gf = []
    all_disp = []

    for period in periods:
        data = load_period(period, data_dir, universe)
        n_total = len(data["features"])
        n_val = compute_val_rows(n_total)
        n_train = n_total - n_val
        if n_val == 0:
            continue

        train_X = data["features"].iloc[:n_train]
        train_y = data["target"].iloc[:n_train]
        val_X = data["features"].iloc[n_train:]
        val_ret = data["returns"].iloc[n_train:]

        model = predictor_cls()
        if hasattr(model, "generate_features"):
            model.generate_features(data["features"])
        model.train(train_X, train_y)
        preds = model.predict(val_X)

        # Enforce cross-sectional demean and align index
        preds = preds.copy().ffill()
        preds = preds.sub(preds.mean(axis=1), axis=0).fillna(0.0)
        if not preds.index.equals(val_ret.index):
            preds.index = val_ret.index

        # Gross vs. Net PnL (mirrors evaluation.backtest)
        gross = (preds.shift(1) * val_ret).sum(axis=1)
        turnover = preds.shift(1).fillna(0.0).diff().abs().sum(axis=1)
        net = gross - transaction_cost * turnover
        gross.iloc[0] = 0.0
        net.iloc[0] = 0.0

        all_gross_pnl.append(gross)
        all_net_pnl.append(net)

        # Gauge-fix (mirrors walkforward_full & city_tools)
        gauge_path = gauge_dir / f"{period}.{universe}.gauge.npy"
        if gauge_path.exists():
            gm = np.load(str(gauge_path))
            cols = preds.columns.tolist()
            numeric_order = sorted(cols, key=lambda c: int(c.split(".")[-1]))
            p_vals = preds[numeric_order].to_numpy(dtype=np.float64)
            p_vals = p_vals - p_vals.mean(axis=1, keepdims=True)

            n_use = min(gm.shape[0], p_vals.shape[0])
            raw_gf = np.einsum("tij,tj->ti", gm[:n_use], p_vals[:n_use])
            norms = np.linalg.norm(raw_gf, axis=1, keepdims=True)
            gf = np.where(norms > 1e-12, raw_gf / np.where(norms > 0, norms, 1.0), 0.0)
            all_gf.append(gf)

            if data.get("dispersion") is not None:
                disp_val = data["dispersion"].iloc[n_train:].to_numpy(dtype=float)
                all_disp.append(disp_val[:n_use])

    # Aggregate across all periods
    concat_gross = pd.concat(all_gross_pnl, ignore_index=True)
    concat_net = pd.concat(all_net_pnl, ignore_index=True)

    gross_sharpe = float(concat_gross.mean() / concat_gross.std()) if concat_gross.std() > 0 else 0.0
    net_sharpe = float(concat_net.mean() / concat_net.std()) if concat_net.std() > 0 else 0.0
    cost_drag = gross_sharpe - net_sharpe

    concat_gf = np.concatenate(all_gf, axis=0)
    ic_series = concat_gf[:, 0]
    ic_mean = float(np.mean(ic_series))
    ic_std = float(np.std(ic_series))

    mean_vec = concat_gf.mean(axis=0)
    concentration = float(np.linalg.norm(mean_vec))
    city = mean_vec / concentration if concentration > 1e-12 else np.zeros_like(mean_vec)
    compression_loss = float(ic_mean - city[0]) if concentration > 1e-12 else float("nan")

    ic_disp = (
        ic_dispersion_corr(ic_series, np.concatenate(all_disp))
        if len(all_disp) == len(all_gf) and all_disp
        else float("nan")
    )

    # Compare against locally archived submissions ("self legacy pot")
    pot_path = Path(archive_dir)
    pot_path.mkdir(parents=True, exist_ok=True)
    sub_name = Path(submission_path).stem

    city_angles = {}
    global_angles = {}
    for f in sorted(pot_path.glob("*.npz")):
        if f.stem == sub_name:
            continue
        saved = np.load(str(f))
        other_city = saved["city"]
        other_gf = saved["gf"]

        # City angular distance (degrees)
        c_dot = np.clip(np.dot(city, other_city), -1.0, 1.0)
        city_angles[f.stem] = float(np.degrees(np.arccos(c_dot)))

        # Global trajectory angular distance (degrees)
        m = min(len(concat_gf), len(other_gf))
        rho_hat = float(np.mean(np.sum(concat_gf[:m] * other_gf[:m], axis=1)))
        global_angles[f.stem] = float(np.degrees(np.arccos(np.clip(rho_hat, -1.0, 1.0))))

    if save_to_pot:
        np.savez_compressed(pot_path / f"{sub_name}.npz", city=city, gf=concat_gf)

    nearest_city_id = min(city_angles, key=city_angles.get) if city_angles else "None"
    nearest_glob_id = min(global_angles, key=global_angles.get) if global_angles else "None"

    summary = {
        "gross_sharpe": gross_sharpe,
        "net_sharpe": net_sharpe,
        "cost_drag": cost_drag,
        "ic": ic_mean,
        "ic_std": ic_std,
        "ic_dispersion_corr": ic_disp,
        "concentration": concentration,
        "compression_loss": compression_loss,
        "self_city_novelty_deg": city_angles.get(nearest_city_id, float("nan")),
        "nearest_local_city": nearest_city_id,
        "self_global_novelty_deg": global_angles.get(nearest_glob_id, float("nan")),
        "nearest_local_signal": nearest_glob_id,
    }

    print(f"\n=== Diagnostics: {sub_name} ===")
    print(f"Sharpe (Net / Gross):   {net_sharpe:+.4f} / {gross_sharpe:+.4f}  (5bp drag: -{cost_drag:.4f})")
    print(f"IC / IC Std:            {ic_mean:+.4f} / {ic_std:.4f}")
    print(f"IC Dispersion Corr:     {ic_disp:+.4f}")
    print(f"Concentration:          {concentration:.4f}")
    print(f"Compression Loss:       {compression_loss:+.4f}")
    print(f"Self City Novelty:      {summary['self_city_novelty_deg']:.2f} deg (vs {nearest_city_id})")
    print(f"Self Global Novelty:    {summary['self_global_novelty_deg']:.2f} deg (vs {nearest_glob_id})")

    return summary


if __name__ == "__main__":
    # Set save_to_pot=True for models you actually submit to AlphaNova
    run_local_diagnostics(
        "Regime_Sign_Flip_Gate_0NJqBi.py",
        save_to_pot=True,
    )
