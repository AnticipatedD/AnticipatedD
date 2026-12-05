import numpy as np
import pandas as pd
from pathlib import Path
from data_loader import list_periods, load_period
from city_tools import compute_gauge_fixed, compute_city, compute_ic, compare_to_cities
from evaluation import backtest

DATA_DIR = "data/train"
UNIVERSE = "small"


def csrank(df: pd.DataFrame) -> pd.DataFrame:
    r = df.rank(axis=1, method="average")
    n = df.notna().sum(axis=1).to_numpy(dtype=np.float64).reshape(-1, 1)
    return ((r - 0.5 * (n + 1.0)) / (0.5 * np.maximum(n - 1.0, 1.0))).fillna(0.0)


def orthogonalize(target_df: pd.DataFrame, basis_df: pd.DataFrame) -> pd.DataFrame:
    t_c = target_df.sub(target_df.mean(axis=1), axis=0).fillna(0.0)
    b_c = basis_df.sub(basis_df.mean(axis=1), axis=0).fillna(0.0)
    num = (t_c * b_c).sum(axis=1)
    den = (b_c * b_c).sum(axis=1)
    beta = np.where(den > 1e-12, num / np.where(den > 1e-12, den, 1.0), 0.0)
    return t_c.sub(b_c.mul(beta, axis=0), axis=0)


def build_candidate_signals(features: pd.DataFrame) -> dict[str, pd.DataFrame]:
    g = {i: features[f"Feature.{i}"] for i in range(1, 7)}
    r = {i: csrank(g[i]) for i in range(1, 7)}

    # Crowded consensus anchors to strip out
    crowd_a = r[6]
    crowd_b = csrank(g[2] - g[4])

    def strip_crowd(df: pd.DataFrame) -> pd.DataFrame:
        u1 = orthogonalize(df, crowd_a)
        u2 = orthogonalize(u1, crowd_b)
        return csrank(u2)

    # Candidate geometric & quantile-asymmetry subspaces (100% contemporaneous)
    candidates = {
        "orth_quad_56": strip_crowd((r[5] ** 2) - (r[6] ** 2)),
        "orth_cubic_6": strip_crowd((r[6] ** 3) - 0.6 * r[6]),
        "orth_cubic_5": strip_crowd((r[5] ** 3) - 0.6 * r[5]),
        "orth_cross_14_56": strip_crowd((r[1] - r[4]) * (r[5] - r[6])),
        "orth_cross_23_56": strip_crowd((r[2] - r[3]) * (r[5] + r[6])),
        "orth_cross_13_45": strip_crowd((r[1] - r[3]) * (r[4] - r[5])),
        "orth_sign_sq_16": strip_crowd(np.sign(r[1]) * (r[6] ** 2)),
        "orth_sign_sq_35": strip_crowd(np.sign(r[3]) * (r[5] ** 2)),
        "orth_abs_asym_26": strip_crowd(r[2].abs() * r[6] - r[6].abs() * r[2]),
        "orth_abs_asym_45": strip_crowd(r[4].abs() * r[5] - r[5].abs() * r[4]),
    }
    return candidates


def smooth_and_band(raw: pd.DataFrame, span1=220, span2=140, slow=2000, band=0.35) -> pd.DataFrame:
    lp1 = raw.ewm(span=span1, min_periods=1).mean()
    lp2 = lp1.ewm(span=span2, min_periods=1).mean()
    tilt = lp2.shift(1).ewm(span=slow, min_periods=1).mean()
    sig = (lp2 - tilt).fillna(0.0)
    p = sig.sub(sig.mean(axis=1), axis=0).fillna(0.0)
    z = p.div(p.std(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0).clip(-2.8, 2.8)
    pos = np.sign(z) * (z.abs() ** 1.35)
    pos = pos.sub(pos.mean(axis=1), axis=0).fillna(0.0)

    arr = pos.to_numpy(dtype=np.float64)
    held = np.zeros_like(arr)
    curr = np.zeros(arr.shape[1], dtype=np.float64)
    for t in range(len(arr)):
        diff = arr[t] - curr
        curr = curr + np.sign(diff) * np.maximum(np.abs(diff) - band, 0.0)
        held[t] = curr
    out = pd.DataFrame(held, index=raw.index, columns=raw.columns)
    return out.sub(out.mean(axis=1), axis=0).fillna(0.0)


def scan_novel_cities():
    periods = list_periods(DATA_DIR, UNIVERSE)
    gauge_dir = Path(DATA_DIR) / "gauge"
    agg_gf = {}
    agg_pnl = {}

    for period in periods:
        data = load_period(period, DATA_DIR, UNIVERSE)
        n_val = min(800, int(0.2 * len(data["features"])))
        if n_val == 0:
            continue
        val_feat = data["features"].iloc[-n_val:]
        val_ret = data["returns"].iloc[-n_val:]
        gauge = np.load(gauge_dir / f"{period}.{UNIVERSE}.gauge.npy")[-n_val:]

        cands = build_candidate_signals(val_feat)
        for name, raw_sig in cands.items():
            pos = smooth_and_band(raw_sig)
            cols = sorted(pos.columns, key=lambda c: int(c.split(".")[-1]))
            pos = pos[cols]
            gf = compute_gauge_fixed(pos.to_numpy(dtype=np.float64), gauge)
            pnl = backtest(pos, val_ret)
            agg_gf.setdefault(name, []).append(gf)
            agg_pnl.setdefault(name, []).append(pnl)

    print(f"{'Candidate':<20} {'Sharpe':>8} {'IC':>8} {'Conc':>8} {'CityNov':>9} {'NearestCity'}")
    print("-" * 75)
    for name in agg_gf:
        gf_all = np.concatenate(agg_gf[name], axis=0)
        pnl_all = pd.concat(agg_pnl[name], ignore_index=True)
        sharpe = float(pnl_all.mean() / pnl_all.std()) if pnl_all.std() > 0 else 0.0
        ic_info = compute_ic(gf_all)
        city = compute_city(gf_all)
        comp = compare_to_cities(city)
        nov_deg = float(comp.iloc[0]["angular_distance_deg"])
        nearest = str(comp.iloc[0]["signal_id"])
        print(
            f"{name:<20} {sharpe:+8.4f} {ic_info['ic_mean']:+8.4f} "
            f"{ic_info['concentration']:8.4f} {nov_deg:8.2f}° {nearest}"
        )


if __name__ == "__main__":
    scan_novel_cities()
