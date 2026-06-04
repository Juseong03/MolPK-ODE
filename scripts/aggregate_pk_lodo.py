"""
Aggregate LODO results across mol_repr × seeds.

Outputs:
  results/pk_lodo/lodo_macro_summary.csv   — macro RMSE per mol_repr (mean ± std across seeds)
  results/pk_lodo/lodo_per_drug_summary.csv — mean RMSE per mol_repr × test_drug
  results/pk_lodo/lodo_long.csv            — raw per-drug per-seed rows
  results/pk_lodo/lodo_delta_vs_no_mol.csv — delta RMSE vs no_mol baseline
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd

import os
import argparse


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LODO_DIR = PROJECT_ROOT / "results" / "pk_lodo"


DRUG_DISPLAY = {
    "lenuzza2016_caffeine": "caffeine",
    "lenuzza2016_dextromethorphan": "dextromethorphan",
    "lenuzza2016_digoxin": "digoxin",
    "lenuzza2016_midazolam": "midazolam",
    "lenuzza2016_paracetamol": "paracetamol",
}

OUTLIER_DRUGS = {"ciprofloxacin"}  # sparse data (9 subjects), high RMSE for all methods


def load_all_results(lodo_dir: Path) -> pd.DataFrame:
    pattern = str(lodo_dir / "lodo_results_*.csv")
    files = sorted(glob.glob(pattern))
    if not files:
        print(f"[aggregate-lodo] No result files found in {lodo_dir}")
        return pd.DataFrame()
    dfs = []
    for f in files:
        df = pd.read_csv(f)
        dfs.append(df)
    combined = pd.concat(dfs, ignore_index=True)
    # Clean drug display names
    combined["test_drug"] = combined["test_drug"].map(
        lambda x: DRUG_DISPLAY.get(x, x)
    )
    return combined


def macro_summary(df: pd.DataFrame) -> pd.DataFrame:
    # Per mol_repr × seed: macro RMSE (mean over test_drug)
    per_seed = (
        df.groupby(["mol_repr", "encoder", "seed"])["test_rmse"]
        .mean()
        .reset_index()
        .rename(columns={"test_rmse": "macro_rmse"})
    )
    # Aggregate across seeds
    summary = (
        per_seed.groupby(["mol_repr", "encoder"])["macro_rmse"]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(columns={"mean": "macro_rmse_mean", "std": "macro_rmse_std", "count": "n_seeds"})
    )
    summary = summary.sort_values("macro_rmse_mean").reset_index(drop=True)
    return summary


def per_drug_summary(df: pd.DataFrame) -> pd.DataFrame:
    # Mean RMSE per mol_repr × test_drug (averaged over seeds)
    per_drug = (
        df.groupby(["mol_repr", "encoder", "test_drug"])["test_rmse"]
        .agg(["mean", "std"])
        .reset_index()
        .rename(columns={"mean": "rmse_mean", "std": "rmse_std"})
    )
    return per_drug


def delta_vs_no_mol(macro: pd.DataFrame) -> pd.DataFrame:
    no_mol_row = macro[macro["mol_repr"] == "no_mol"]
    if no_mol_row.empty:
        return pd.DataFrame()
    baseline_rmse = no_mol_row.iloc[0]["macro_rmse_mean"]
    delta = macro.copy()
    delta["delta_vs_no_mol"] = delta["macro_rmse_mean"] - baseline_rmse
    delta["pct_change_vs_no_mol"] = 100.0 * delta["delta_vs_no_mol"] / baseline_rmse
    return delta.sort_values("macro_rmse_mean")


def pivot_per_drug(per_drug: pd.DataFrame) -> pd.DataFrame:
    pivot = per_drug.pivot_table(
        index="test_drug", columns="mol_repr", values="rmse_mean"
    ).reset_index()
    # Add no_mol delta columns
    if "no_mol" in pivot.columns:
        for col in [c for c in pivot.columns if c not in ("test_drug", "no_mol")]:
            pivot[f"delta_{col}_vs_no_mol"] = pivot[col] - pivot["no_mol"]
    return pivot


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate LODO results")
    parser.add_argument(
        "--lodo-dir",
        default=os.environ.get("LODO_DIR", str(DEFAULT_LODO_DIR)),
        help="Directory containing lodo_results_*.csv files",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    lodo_dir = Path(args.lodo_dir)
    df = load_all_results(lodo_dir)
    if df.empty:
        return

    print(f"[aggregate-lodo] Loaded {len(df)} rows from {df['seed'].nunique()} seeds, "
          f"{df['mol_repr'].nunique()} representations, {df['test_drug'].nunique()} drugs")

    macro = macro_summary(df)
    per_drug = per_drug_summary(df)
    delta = delta_vs_no_mol(macro)
    pivot = pivot_per_drug(per_drug)

    macro.to_csv(lodo_dir / "lodo_macro_summary.csv", index=False)
    per_drug.to_csv(lodo_dir / "lodo_per_drug_summary.csv", index=False)
    df.to_csv(lodo_dir / "lodo_long.csv", index=False)
    if not delta.empty:
        delta.to_csv(lodo_dir / "lodo_delta_vs_no_mol.csv", index=False)
    pivot.to_csv(lodo_dir / "lodo_per_drug_pivot.csv", index=False)

    print("\n[aggregate-lodo] Macro RMSE summary (lower = better):")
    print(macro.to_string(index=False))

    if not delta.empty:
        print("\n[aggregate-lodo] Delta vs no_mol (negative = better than no_mol):")
        print(delta[["mol_repr", "encoder", "macro_rmse_mean", "macro_rmse_std", "delta_vs_no_mol", "pct_change_vs_no_mol"]].to_string(index=False))

    # Sensitivity: exclude outlier drugs
    df_excl = df[~df["test_drug"].isin(OUTLIER_DRUGS)]
    if len(df_excl) < len(df):
        macro_excl = macro_summary(df_excl)
        delta_excl = delta_vs_no_mol(macro_excl)
        excl_list = ", ".join(sorted(OUTLIER_DRUGS))
        print(f"\n[aggregate-lodo] Sensitivity (excluding {excl_list}):")
        if not delta_excl.empty:
            print(delta_excl[["mol_repr", "macro_rmse_mean", "macro_rmse_std", "delta_vs_no_mol", "pct_change_vs_no_mol"]].to_string(index=False))
        macro_excl.to_csv(lodo_dir / "lodo_macro_summary_excl_outliers.csv", index=False)

    print("\n[aggregate-lodo] Per-drug RMSE by mol_repr:")
    print(pivot.to_string(index=False))

    print(f"\n[aggregate-lodo] Results saved to {lodo_dir}")


if __name__ == "__main__":
    main()
