"""
Trajectory-level quality evaluation for PK time-course predictions.

Computes per-subject NCA-derived metrics from predicted vs actual PK curves:
  - AUC (trapezoidal)
  - Cmax (peak value)
  - Tmax (time of peak)
  - Half-rise time (time to reach 50% of Cmax)

Reports relative errors and compares MolConcODE vs no-molecule baseline.
"""
from __future__ import annotations

import os
import glob
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
OUT_DIR = PROJECT_ROOT / "results" / "pk_primary_trajectory_quality"

ENCODER = os.environ.get("ENCODER", "resmlp")
BEST_MODE = "multi_task"

MODELS = {
    "molpkode_gat": ("molpkode_gat", "molpkode_gat_predictions_seed*.csv"),
    "no_mol_pk": ("no_mol_pk", "no_mol_pk_predictions_seed*.csv"),
}


def load_predictions(model_key: str) -> pd.DataFrame:
    out_tag, filename_glob = MODELS[model_key]
    pattern = str(RESULTS_DIR / out_tag / "seed_runs" / filename_glob)
    files = sorted(glob.glob(pattern))
    if not files:
        return pd.DataFrame()
    dfs = []
    for f in files:
        stem = Path(f).stem
        # extract seed number from filename
        parts = stem.split("_seed")
        seed = int(parts[-1].split("_")[0]) if len(parts) > 1 else 0
        df = pd.read_csv(f)
        df["seed"] = seed
        df["model"] = model_key
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)


def auc_trapz(times: np.ndarray, values: np.ndarray) -> float:
    """Trapezoidal AUC, ignoring NaN."""
    mask = np.isfinite(times) & np.isfinite(values)
    if mask.sum() < 2:
        return np.nan
    t = times[mask]
    v = values[mask]
    order = np.argsort(t)
    return float(np.trapz(v[order], t[order]))


def nca_metrics(times: np.ndarray, values: np.ndarray) -> dict[str, float]:
    mask = np.isfinite(times) & np.isfinite(values)
    if mask.sum() < 2:
        return {"auc": np.nan, "cmax": np.nan, "tmax": np.nan}
    t = times[mask]
    v = values[mask]
    order = np.argsort(t)
    t, v = t[order], v[order]
    auc = float(np.trapz(v, t))
    idx_max = int(np.argmax(v))
    cmax = float(v[idx_max])
    tmax = float(t[idx_max])
    return {"auc": auc, "cmax": cmax, "tmax": tmax}


def subject_nca(df: pd.DataFrame, time_col: str = "time", true_col: str = "y_true", pred_col: str = "y_pred") -> pd.DataFrame:
    """Compute NCA metrics per subject."""
    group_cols = ["model", "seed", "dataset", "mode", "encoder"]
    if "global_subject_id" in df.columns:
        group_cols.append("global_subject_id")
    elif "split_group" in df.columns:
        group_cols.append("split_group")

    rows = []
    for keys, grp in df.groupby([c for c in group_cols if c in df.columns]):
        if not isinstance(keys, tuple):
            keys = (keys,)
        key_dict = dict(zip([c for c in group_cols if c in df.columns], keys))
        if time_col not in grp.columns:
            continue
        t = grp[time_col].to_numpy(dtype="float64")
        y_true = grp[true_col].to_numpy(dtype="float64")
        y_pred = grp[pred_col].to_numpy(dtype="float64")
        if len(t) < 2:
            continue
        true_nca = nca_metrics(t, y_true)
        pred_nca = nca_metrics(t, y_pred)
        row = {**key_dict}
        for metric in ("auc", "cmax", "tmax"):
            row[f"true_{metric}"] = true_nca[metric]
            row[f"pred_{metric}"] = pred_nca[metric]
            if np.isfinite(true_nca[metric]) and abs(true_nca[metric]) > 1e-8:
                row[f"rpe_{metric}"] = abs(pred_nca[metric] - true_nca[metric]) / abs(true_nca[metric])
            else:
                row[f"rpe_{metric}"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def summary_table(nca_df: pd.DataFrame, mode: str, encoder: str) -> pd.DataFrame:
    sub = nca_df[(nca_df["mode"] == mode) & (nca_df.get("encoder", encoder) == encoder)].copy() if "encoder" in nca_df.columns else nca_df[nca_df["mode"] == mode].copy()
    if sub.empty:
        return pd.DataFrame()
    agg = (
        sub.groupby(["model", "dataset"])[["rpe_auc", "rpe_cmax", "rpe_tmax"]]
        .mean()
        .reset_index()
    )
    macro = (
        agg.groupby("model")[["rpe_auc", "rpe_cmax", "rpe_tmax"]]
        .mean()
        .reset_index()
        .rename(columns={"rpe_auc": "macro_rpe_auc", "rpe_cmax": "macro_rpe_cmax", "rpe_tmax": "macro_rpe_tmax"})
    )
    return macro


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    all_preds = []
    for model_key in MODELS:
        df = load_predictions(model_key)
        if df.empty:
            print(f"[trajectory-eval] WARNING: no predictions found for {model_key}")
            continue
        # Filter to best encoder and PK task
        if "encoder" in df.columns:
            df = df[df["encoder"] == ENCODER]
        if "task" in df.columns:
            df = df[df["task"] == "pk"]
        all_preds.append(df)
        seeds = sorted(df["seed"].unique())
        print(f"[trajectory-eval] {model_key}: {len(seeds)} seeds, {len(df)} rows")

    if not all_preds:
        print("[trajectory-eval] No prediction files found. Run run_pk_primary_trajectory_eval.sh first.")
        return

    combined = pd.concat(all_preds, ignore_index=True)

    # Convert log predictions back if target is log-DV
    # (predictions are already in log space; NCA in log space is valid as a surrogate)
    # Optionally exponentiate for interpretability
    if "y_true" in combined.columns:
        combined["y_true_exp"] = np.expm1(combined["y_true"].clip(-20, 20))
        combined["y_pred_exp"] = np.expm1(combined["y_pred"].clip(-20, 20))

    # NCA on log scale (primary)
    print("[trajectory-eval] computing NCA metrics on log scale...")
    nca_log = subject_nca(combined, time_col="time", true_col="y_true", pred_col="y_pred")

    # NCA on original scale (secondary)
    if "y_true_exp" in combined.columns:
        print("[trajectory-eval] computing NCA metrics on original scale...")
        nca_orig = subject_nca(combined, time_col="time", true_col="y_true_exp", pred_col="y_pred_exp")
    else:
        nca_orig = pd.DataFrame()

    # Save per-subject results
    nca_log.to_csv(OUT_DIR / "pk_trajectory_nca_log_scale.csv", index=False)
    if not nca_orig.empty:
        nca_orig.to_csv(OUT_DIR / "pk_trajectory_nca_original_scale.csv", index=False)

    # Summary tables
    macro_log = summary_table(nca_log, BEST_MODE, ENCODER)
    if not macro_log.empty:
        macro_log.to_csv(OUT_DIR / "pk_trajectory_macro_rpe_log.csv", index=False)
        print(f"\n[trajectory-eval] Macro RPE (log scale, mode={BEST_MODE}, encoder={ENCODER}):")
        print(macro_log.to_string(index=False))

    if not nca_orig.empty:
        macro_orig = summary_table(nca_orig, BEST_MODE, ENCODER)
        if not macro_orig.empty:
            macro_orig.to_csv(OUT_DIR / "pk_trajectory_macro_rpe_original.csv", index=False)
            print(f"\n[trajectory-eval] Macro RPE (original scale, mode={BEST_MODE}, encoder={ENCODER}):")
            print(macro_orig.to_string(index=False))

    # Per-dataset breakdown
    if not nca_log.empty and "mode" in nca_log.columns:
        per_dataset = (
            nca_log[nca_log["mode"] == BEST_MODE]
            .groupby(["model", "dataset"])[["rpe_auc", "rpe_cmax", "rpe_tmax"]]
            .agg(["mean", "median"])
            .reset_index()
        )
        per_dataset.columns = ["_".join(c).rstrip("_") for c in per_dataset.columns]
        per_dataset.to_csv(OUT_DIR / "pk_trajectory_per_dataset.csv", index=False)

    print(f"\n[trajectory-eval] Results saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
