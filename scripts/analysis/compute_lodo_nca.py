"""
NCA (Non-Compartmental Analysis) metrics from LODO predictions.

Strategy:
  - All metrics computed per-subject in original concentration space (expm1 of log1p preds)
  - Per-drug aggregation first (macro-average), then across drugs
    → each drug contributes equally regardless of N subjects
  - Drugs with any negative true concentrations excluded from AUC (log1p artefact)
  - Cmax/AUC reported as relative error: (pred - true) / true × 100%
  - Geometric mean fold error (GMFE) as the primary summary statistic

Outputs:
  results/pk_lodo/lodo_nca_summary.csv       — macro GMFE per mol_repr
  results/pk_lodo/lodo_nca_per_drug.csv      — GMFE per mol_repr × drug
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LODO_DIR = PROJECT_ROOT / "results" / "pk_lodo"

DRUG_DISPLAY = {
    "lenuzza2016_caffeine": "caffeine",
    "lenuzza2016_dextromethorphan": "dextromethorphan",
    "lenuzza2016_digoxin": "digoxin",
    "lenuzza2016_midazolam": "midazolam",
    "lenuzza2016_paracetamol": "paracetamol",
}

# Drugs excluded from analysis due to data artefacts
SKIP_DRUGS = {
    "ciprofloxacin",    # extreme data artefact (billions ng/mL)
}


def trapz_auc(times: np.ndarray, concs: np.ndarray) -> float:
    order = np.argsort(times)
    t, c = times[order], concs[order]
    _, idx = np.unique(t, return_index=True)
    t, c = t[idx], c[idx]
    if len(t) < 2:
        return np.nan
    return float(np.trapz(c, t))


def gmfe(true_vals: np.ndarray, pred_vals: np.ndarray) -> float:
    """Geometric Mean Fold Error: exp(mean(|log(pred/true)|))."""
    mask = (true_vals > 0) & (pred_vals > 0) & np.isfinite(true_vals) & np.isfinite(pred_vals)
    if mask.sum() == 0:
        return np.nan
    return float(np.exp(np.mean(np.abs(np.log(pred_vals[mask] / true_vals[mask])))))


def mpe(true_vals: np.ndarray, pred_vals: np.ndarray) -> float:
    """Mean Prediction Error (bias), %."""
    mask = (true_vals > 0) & np.isfinite(true_vals) & np.isfinite(pred_vals)
    if mask.sum() == 0:
        return np.nan
    return float(np.mean((pred_vals[mask] - true_vals[mask]) / true_vals[mask]) * 100)


def mape(true_vals: np.ndarray, pred_vals: np.ndarray) -> float:
    """Mean Absolute Percentage Error."""
    mask = (true_vals > 0) & np.isfinite(true_vals) & np.isfinite(pred_vals)
    if mask.sum() == 0:
        return np.nan
    return float(np.mean(np.abs(pred_vals[mask] - true_vals[mask]) / true_vals[mask]) * 100)


def within_fold(true_vals: np.ndarray, pred_vals: np.ndarray, fold: float = 2.0) -> float:
    """Fraction of predictions within fold-error of truth."""
    mask = (true_vals > 0) & (pred_vals > 0) & np.isfinite(true_vals) & np.isfinite(pred_vals)
    if mask.sum() == 0:
        return np.nan
    fe = np.maximum(pred_vals[mask] / true_vals[mask], true_vals[mask] / pred_vals[mask])
    return float(np.mean(fe <= fold) * 100)


def nca_per_subject(g: pd.DataFrame) -> dict | None:
    """Compute Cmax and AUC for one subject."""
    g = g[g["time"] >= 0].copy()
    if len(g) < 2:
        return None
    c_true = np.clip(np.expm1(g["y_true"].to_numpy(dtype="float64")), 0, None)
    c_pred = np.clip(np.expm1(g["y_pred"].to_numpy(dtype="float64")), 0, None)
    t = g["time"].to_numpy(dtype="float64")
    return {
        "cmax_true": float(np.max(c_true)),
        "cmax_pred": float(np.max(c_pred)),
        "auc_true": trapz_auc(t, c_true),
        "auc_pred": trapz_auc(t, c_pred),
    }


def compute_nca(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (drug, mol_repr, seed, subj), g in df.groupby(
        ["test_drug", "mol_repr", "seed", "global_subject_id"]
    ):
        if drug in SKIP_DRUGS:
            continue
        nca = nca_per_subject(g)
        if nca is None:
            continue
        rows.append({"test_drug": drug, "mol_repr": mol_repr, "seed": seed, "subject": subj, **nca})
    return pd.DataFrame(rows)


def drug_has_auc_artefact(g: pd.DataFrame) -> bool:
    """Return True if drug has negative or zero true concentrations → AUC unreliable."""
    c = np.expm1(g["y_true"].to_numpy(dtype="float64"))
    return bool((c < 0).any())


def per_drug_metrics(nca_df: pd.DataFrame) -> pd.DataFrame:
    """Compute GMFE/MAPE/MPE per drug × mol_repr, with AUC exclusion for artefact drugs."""
    # Find drugs where AUC artefacts exist (across any repr)
    auc_ok_drugs = set()
    for drug, g in nca_df.groupby("test_drug"):
        if g["auc_true"].gt(0).all() and g["auc_pred"].gt(0).all():
            auc_ok_drugs.add(drug)

    rows = []
    for (mol_repr, drug), g in nca_df.groupby(["mol_repr", "test_drug"]):
        row = {"mol_repr": mol_repr, "test_drug": drug, "n_subjects": len(g) // g["seed"].nunique()}

        # Cmax metrics (always computed)
        row["cmax_gmfe"] = gmfe(g["cmax_true"].values, g["cmax_pred"].values)
        row["cmax_mape"] = mape(g["cmax_true"].values, g["cmax_pred"].values)
        row["cmax_mpe"] = mpe(g["cmax_true"].values, g["cmax_pred"].values)
        row["cmax_within2fold"] = within_fold(g["cmax_true"].values, g["cmax_pred"].values, 2.0)

        # AUC metrics (only for clean drugs)
        if drug in auc_ok_drugs:
            row["auc_gmfe"] = gmfe(g["auc_true"].values, g["auc_pred"].values)
            row["auc_mape"] = mape(g["auc_true"].values, g["auc_pred"].values)
            row["auc_mpe"] = mpe(g["auc_true"].values, g["auc_pred"].values)
            row["auc_within2fold"] = within_fold(g["auc_true"].values, g["auc_pred"].values, 2.0)
        else:
            row["auc_gmfe"] = row["auc_mape"] = row["auc_mpe"] = row["auc_within2fold"] = np.nan

        rows.append(row)
    return pd.DataFrame(rows)


def macro_summary(per_drug: pd.DataFrame) -> pd.DataFrame:
    """Macro-average across drugs (per-seed for t-test)."""
    # Per seed: average across drugs
    nca_full = pd.read_csv(LODO_DIR / "lodo_nca_subjects.csv")  # written below
    auc_ok_drugs = per_drug.dropna(subset=["auc_gmfe"])["test_drug"].unique()

    per_seed_rows = []
    for (mol_repr, seed), g in nca_full.groupby(["mol_repr", "seed"]):
        row = {"mol_repr": mol_repr, "seed": seed}
        row["cmax_gmfe"] = gmfe(g["cmax_true"].values, g["cmax_pred"].values)
        g_auc = g[g["test_drug"].isin(auc_ok_drugs)]
        row["auc_gmfe"] = gmfe(g_auc["auc_true"].values, g_auc["auc_pred"].values) if len(g_auc) else np.nan
        per_seed_rows.append(row)

    per_seed = pd.DataFrame(per_seed_rows)
    agg = per_seed.groupby("mol_repr").agg(
        cmax_gmfe_mean=("cmax_gmfe", "mean"),
        cmax_gmfe_std=("cmax_gmfe", "std"),
        auc_gmfe_mean=("auc_gmfe", "mean"),
        auc_gmfe_std=("auc_gmfe", "std"),
        n_seeds=("seed", "count"),
    ).reset_index()
    return agg.sort_values("cmax_gmfe_mean"), per_seed


def paired_ttest(per_seed: pd.DataFrame, metric: str = "cmax_gmfe") -> None:
    pivot = per_seed.pivot(index="seed", columns="mol_repr", values=metric)
    if "no_mol" not in pivot.columns:
        return
    nm = pivot["no_mol"].values
    print(f"\n  Paired t-test {metric} vs no_mol:")
    for r in [c for c in pivot.columns if c != "no_mol"]:
        if r not in pivot:
            continue
        diffs = pivot[r].values - nm
        t, p = stats.ttest_1samp(diffs[~np.isnan(diffs)], 0)
        pct = 100 * np.nanmean(diffs) / np.nanmean(nm)
        print(f"    {r:12s}: Δ={pct:+.1f}%  t={t:.3f}  p={p:.4f}")


def main():
    print("[nca] Loading prediction files ...")
    files = sorted(glob.glob(str(LODO_DIR / "lodo_predictions_*.csv")))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["test_drug"] = df["test_drug"].map(lambda x: DRUG_DISPLAY.get(x, x))
    print(f"[nca] {len(df)} rows, mol_repr: {sorted(df['mol_repr'].unique())}")

    print("[nca] Computing NCA per subject ...")
    nca_subj = compute_nca(df)
    nca_subj.to_csv(LODO_DIR / "lodo_nca_subjects.csv", index=False)

    print("[nca] Aggregating per drug ...")
    per_drug = per_drug_metrics(nca_subj)
    per_drug.to_csv(LODO_DIR / "lodo_nca_per_drug.csv", index=False)

    macro, per_seed = macro_summary(per_drug)
    macro.to_csv(LODO_DIR / "lodo_nca_summary.csv", index=False)

    # Print results
    nm_cmax = macro.loc[macro["mol_repr"] == "no_mol", "cmax_gmfe_mean"].values
    nm_auc = macro.loc[macro["mol_repr"] == "no_mol", "auc_gmfe_mean"].values

    print("\n[nca] === Macro NCA summary (GMFE; lower = better) ===")
    print(f"{'mol_repr':12s} {'Cmax GMFE':>10} {'vs no_mol':>10} {'AUC GMFE':>10} {'vs no_mol':>10}")
    print("-" * 55)
    for _, row in macro.iterrows():
        cmax_vs = f"{100*(row['cmax_gmfe_mean']/nm_cmax[0]-1):+.1f}%" if len(nm_cmax) else "—"
        auc_vs = f"{100*(row['auc_gmfe_mean']/nm_auc[0]-1):+.1f}%" if len(nm_auc) and not np.isnan(row['auc_gmfe_mean']) else "—"
        auc_str = f"{row['auc_gmfe_mean']:.3f}" if not np.isnan(row.get('auc_gmfe_mean', np.nan)) else "—"
        print(f"{row['mol_repr']:12s} {row['cmax_gmfe_mean']:10.3f} {cmax_vs:>10} {auc_str:>10} {auc_vs:>10}")

    paired_ttest(per_seed, "cmax_gmfe")
    paired_ttest(per_seed, "auc_gmfe")

    # Per-drug Cmax GMFE pivot
    print("\n[nca] === Per-drug Cmax GMFE by mol_repr ===")
    pivot_cmax = per_drug.pivot_table(index="test_drug", columns="mol_repr", values="cmax_gmfe")
    print(pivot_cmax.round(3).to_string())

    print(f"\n[nca] Saved to {LODO_DIR}")


if __name__ == "__main__":
    main()
