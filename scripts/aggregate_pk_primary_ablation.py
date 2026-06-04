"""Aggregate ablation study results and produce a comparison table."""
from __future__ import annotations

import os
import glob
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
OUT_DIR = PROJECT_ROOT / "results" / "pk_primary_ablation"

GRAPH_ENCODER = os.environ.get("GRAPH_ENCODER", "gat")
ENCODER = os.environ.get("ENCODER", "resmlp")

ABLATION_CONFIGS = [
    "full",
    "no_dose_hist",
    "dynamics_none",
    "dynamics_generic",
    "no_mol",
    "no_indicators",
]

ABLATION_LABELS = {
    "full": "Full model",
    "no_dose_hist": "w/o Dose history",
    "dynamics_none": "w/o ODE (MLP)",
    "dynamics_generic": "Generic ODE (no physics prior)",
    "no_mol": "w/o Molecular graph ([NO_MOL] only)",
    "no_indicators": "w/o Dataset/Drug indicators",
}


def load_ablation(config: str) -> pd.DataFrame:
    out_tag = f"pk_primary_ablation_{config}_{GRAPH_ENCODER}"
    pattern = str(RESULTS_DIR / out_tag / "seed_runs" / f"{out_tag}_seed*.csv")
    files = sorted(glob.glob(pattern))
    if not files:
        return pd.DataFrame()
    dfs = []
    for f in files:
        seed = int(Path(f).stem.split("_seed")[-1])
        df = pd.read_csv(f)
        df["seed"] = seed
        df["ablation"] = config
        df["ablation_label"] = ABLATION_LABELS.get(config, config)
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)


def compute_macro_rmse(df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-dataset mean RMSE across seeds, then macro-average."""
    per_dataset = (
        df.groupby(["ablation", "ablation_label", "dataset", "mode"])["test_rmse"]
        .mean()
        .reset_index()
        .rename(columns={"test_rmse": "test_rmse_mean"})
    )
    macro = (
        per_dataset.groupby(["ablation", "ablation_label", "mode"])
        .agg(
            macro_rmse_mean=("test_rmse_mean", "mean"),
            macro_rmse_median=("test_rmse_mean", "median"),
            n_datasets=("dataset", "nunique"),
        )
        .reset_index()
    )
    return macro


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    all_dfs = []
    missing = []
    for config in ABLATION_CONFIGS:
        df = load_ablation(config)
        if df.empty:
            print(f"[ablation-agg] WARNING: no results found for {config}")
            missing.append(config)
            continue
        all_dfs.append(df)
        seeds = sorted(df["seed"].unique())
        datasets = sorted(df["dataset"].unique())
        print(f"[ablation-agg] {config}: {len(seeds)} seeds, {len(datasets)} datasets")

    if not all_dfs:
        print("[ablation-agg] No results found. Run the ablation experiments first.")
        return

    combined = pd.concat(all_dfs, ignore_index=True)
    if missing:
        print(f"[ablation-agg] Missing configs: {missing}")

    # Filter to PK task and best encoder
    pk = combined[(combined["task"] == "pk") & (combined["encoder"] == ENCODER)].copy()
    if pk.empty:
        print(f"[ablation-agg] WARNING: no PK rows for encoder={ENCODER}. Using all encoders.")
        pk = combined[combined["task"] == "pk"].copy()

    # Per-seed per-dataset summary
    long = (
        pk.groupby(["ablation", "ablation_label", "dataset", "mode", "seed"])["test_rmse"]
        .mean()
        .reset_index()
    )

    # Mean ± std across seeds per dataset per mode
    seed_agg = (
        long.groupby(["ablation", "ablation_label", "dataset", "mode"])
        .agg(
            test_rmse_mean=("test_rmse", "mean"),
            test_rmse_std=("test_rmse", "std"),
            n_seeds=("seed", "nunique"),
        )
        .reset_index()
    )

    # Macro RMSE (mean over datasets)
    macro = (
        seed_agg.groupby(["ablation", "ablation_label", "mode"])
        .agg(
            macro_rmse_mean=("test_rmse_mean", "mean"),
            macro_rmse_median=("test_rmse_mean", "median"),
            n_datasets=("dataset", "nunique"),
        )
        .reset_index()
        .sort_values("macro_rmse_mean")
    )

    # Pivot table: ablation vs dataset for multi_task mode (primary)
    best_mode = "multi_task"
    pivot_data = seed_agg[seed_agg["mode"] == best_mode].pivot_table(
        index=["ablation", "ablation_label"],
        columns="dataset",
        values="test_rmse_mean",
    )

    # Delta vs full model (positive = worse, negative = better)
    full_macro = macro[macro["ablation"] == "full"][["mode", "macro_rmse_mean"]].rename(
        columns={"macro_rmse_mean": "full_rmse"}
    )
    macro_with_delta = macro.merge(full_macro, on="mode", how="left")
    macro_with_delta["delta_vs_full"] = macro_with_delta["macro_rmse_mean"] - macro_with_delta["full_rmse"]
    macro_with_delta = macro_with_delta.sort_values(["mode", "macro_rmse_mean"])

    # Save outputs
    long.to_csv(OUT_DIR / "pk_primary_ablation_long.csv", index=False)
    seed_agg.to_csv(OUT_DIR / "pk_primary_ablation_dataset_summary.csv", index=False)
    macro_with_delta.to_csv(OUT_DIR / "pk_primary_ablation_macro_summary.csv", index=False)
    pivot_data.to_csv(OUT_DIR / "pk_primary_ablation_pivot.csv")

    print(f"\n[ablation-agg] Macro RMSE by ablation (mode={best_mode}, encoder={ENCODER}):")
    mt = macro_with_delta[macro_with_delta["mode"] == best_mode][
        ["ablation_label", "macro_rmse_mean", "macro_rmse_median", "delta_vs_full", "n_datasets"]
    ].sort_values("macro_rmse_mean")
    print(mt.to_string(index=False))
    print(f"\n[ablation-agg] Results saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
