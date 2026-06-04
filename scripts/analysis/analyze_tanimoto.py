"""
Tanimoto similarity analysis for 14 LODO drugs.

Outputs:
  results/figures/fig_tanimoto_heatmap.pdf/png   — pairwise similarity matrix
  results/figures/fig_tanimoto_vs_lodo.pdf/png   — max train similarity vs LODO improvement
  results/pk_lodo/tanimoto_matrix.csv            — raw similarity matrix
  results/pk_lodo/tanimoto_train_sim.csv         — per-drug max-train-similarity + LODO deltas
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs

LODO_DIR = PROJECT_ROOT / "results" / "pk_lodo"
FIG_DIR  = PROJECT_ROOT / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ── Drug SMILES (from pk_primary_smiles_strict.csv) ────────────────────────────
DRUG_SMILES = {
    "warfarin":                  "CC(=O)CC(C1=CC=CC=C1)C2=C(C3=CC=CC=C3OC2=O)O",
    "ciprofloxacin":             "C1CC1N2C=C(C(=O)C3=CC(=C(C=C32)N4CCNCC4)F)C(=O)O",
    "theophylline":              "CN1C2=C(C(=O)N(C1=O)C)NC=N2",
    "bedaquiline":               "CN(C)CC[C@@](C1=CC=CC2=CC=CC=C21)([C@H](C3=CC=CC=C3)C4=C(N=C5C=CC(=CC5=C4)Br)OC)O",
    "moxifloxacin":              "COC1=C2C(=CC(=C1N3C[C@@H]4CCCN[C@@H]4C3)F)C(=O)C(=CN2C5CC5)C(=O)O",
    "remifentanil":              "CCC(=O)N(C1(CCN(CC1)CCC(=O)OC)C(=O)OC)C2=CC=CC=C2",
    "rifampicin":                "C[C@H]1/C=C/C=C(\\C(=O)NC2=C(C(=C3C(=C2O)C(=C(C4=C3C(=O)[C@](O4)(O/C=C/[C@@H]([C@H]([C@H]([C@@H]([C@@H]([C@@H]([C@H]1O)C)O)C)OC(=O)C)C)OC)C)C)O)O)/C=N/N5CCN(CC5)C)/C",
    "meropenem":                 "C[C@@H]1[C@@H]2[C@H](C(=O)N2C(=C1S[C@H]3C[C@H](NC3)C(=O)N(C)C)C(=O)O)[C@@H](C)O",
    "tamoxifen":                 "CC/C(=C(\\C1=CC=CC=C1)/C2=CC=C(C=C2)OCCN(C)C)/C3=CC=CC=C3",
    "caffeine":                  "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "midazolam":                 "CC1=NC=C2N1C3=C(C=C(C=C3)Cl)C(=NC2)C4=CC=CC=C4F",
    "dextromethorphan":          "CN1CC[C@@]23CCCC[C@@H]2[C@@H]1CC4=C3C=C(C=C4)OC",
    "digoxin":                   "C[C@@H]1[C@H]([C@H](C[C@@H](O1)O[C@@H]2[C@H](O[C@H](C[C@@H]2O)O[C@@H]3[C@H](O[C@H](C[C@@H]3O)O[C@H]4CC[C@]5([C@@H](C4)CC[C@@H]6[C@@H]5C[C@H]([C@]7([C@@]6(CC[C@@H]7C8=CC(=O)OC8)O)C)O)C)C)C)O)O",
    "paracetamol":               "CC(=O)NC1=CC=C(C=C1)O",
}

# Display names for Lenuzza2016 drugs
DISPLAY = {
    "lenuzza2016_caffeine":       "caffeine",
    "lenuzza2016_dextromethorphan": "dextromethorphan",
    "lenuzza2016_digoxin":        "digoxin",
    "lenuzza2016_midazolam":      "midazolam",
    "lenuzza2016_paracetamol":    "paracetamol",
}

# Lenuzza2016 cocktail drugs (small N, simultaneous dosing — known ChemBERTa weakness)
COCKTAIL_DRUGS = {"caffeine", "dextromethorphan", "digoxin", "midazolam", "paracetamol"}

FONT_SIZE = 10
plt.rcParams.update({
    "font.size": FONT_SIZE,
    "axes.titlesize": FONT_SIZE + 1,
    "axes.labelsize": FONT_SIZE,
    "xtick.labelsize": FONT_SIZE - 1,
    "ytick.labelsize": FONT_SIZE - 1,
    "legend.fontsize": FONT_SIZE - 1,
    "figure.dpi": 150,
})


def morgan_fp(smiles: str, radius: int = 2, n_bits: int = 2048):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)


def compute_tanimoto_matrix(drugs: list[str], smiles_map: dict[str, str]) -> np.ndarray:
    fps = [morgan_fp(smiles_map[d]) for d in drugs]
    n = len(drugs)
    mat = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if fps[i] is None or fps[j] is None:
                mat[i, j] = np.nan
            else:
                mat[i, j] = DataStructs.TanimotoSimilarity(fps[i], fps[j])
    return mat


# ── Figure A: Heatmap ──────────────────────────────────────────────────────────

def fig_heatmap(drugs: list[str], mat: np.ndarray):
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(mat, cmap="YlOrRd", vmin=0, vmax=1, aspect="auto")

    ax.set_xticks(range(len(drugs)))
    ax.set_yticks(range(len(drugs)))
    ax.set_xticklabels(drugs, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(drugs, fontsize=8)

    # Annotate cells
    for i in range(len(drugs)):
        for j in range(len(drugs)):
            v = mat[i, j]
            tc = "white" if v > 0.6 else "black"
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5, color=tc)

    # Mark cocktail drugs with * on tick labels
    for ax_tick_labels in [ax.get_xticklabels(), ax.get_yticklabels()]:
        for lbl in ax_tick_labels:
            if lbl.get_text() in COCKTAIL_DRUGS:
                lbl.set_color("#b91c1c")

    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("Tanimoto similarity (Morgan FP, r=2)")
    ax.set_title("Pairwise Tanimoto Similarity — 14 LODO Drugs\n"
                 "(red labels = Lenuzza2016 cocktail drugs)")
    fig.tight_layout()

    path = FIG_DIR / "fig_tanimoto_heatmap.pdf"
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(str(path).replace(".pdf", ".png"), bbox_inches="tight", dpi=200)
    print(f"[tanimoto] Heatmap → {path}")
    plt.close(fig)


# ── Figure B: Max-train-similarity vs LODO improvement ────────────────────────

def fig_similarity_vs_improvement(drugs: list[str], mat: np.ndarray,
                                  per_drug_pivot: pd.DataFrame):
    """
    X axis: max Tanimoto similarity to training drugs (when test drug is held out)
    Y axis: % RMSE change vs no_mol for ChemBERTa and GCN
    """
    drug_idx = {d: i for i, d in enumerate(drugs)}

    rows = []
    for drug in drugs:
        i = drug_idx[drug]
        # Training drugs = all others
        train_sims = [mat[i, j] for j, d in enumerate(drugs) if d != drug]
        max_sim = float(np.nanmax(train_sims))
        mean_sim = float(np.nanmean(train_sims))
        row = {"drug": drug, "max_train_sim": max_sim, "mean_train_sim": mean_sim,
               "is_cocktail": drug in COCKTAIL_DRUGS}
        rows.append(row)
    sim_df = pd.DataFrame(rows)

    # Merge with per-drug LODO results
    if per_drug_pivot is None or per_drug_pivot.empty:
        print("[tanimoto] No per-drug pivot — skipping scatter plot"); return sim_df
    pivot = per_drug_pivot.copy()
    # Normalize drug names
    pivot["drug_norm"] = pivot["test_drug"].map(lambda x: DISPLAY.get(x, x))
    sim_df["drug_norm"] = sim_df["drug"]

    merged = sim_df.merge(pivot, on="drug_norm", how="inner")
    if merged.empty:
        print("[tanimoto] Merge empty — check drug name alignment"); return sim_df

    reprs_to_plot = [c for c in ["chemberta", "graph_gcn", "graph_gat", "morgan_fp"]
                     if c in merged.columns and "no_mol" in merged.columns]
    if not reprs_to_plot:
        print("[tanimoto] Missing repr columns"); return sim_df

    # Compute % change vs no_mol
    for r in reprs_to_plot:
        merged[f"pct_{r}"] = 100 * (merged[r] - merged["no_mol"]) / merged["no_mol"]

    colors_repr = {"chemberta": "#2563eb", "graph_gcn": "#16a34a",
                   "graph_gat": "#86efac", "morgan_fp": "#dc2626"}
    labels_repr = {"chemberta": "ChemBERTa", "graph_gcn": "GCN",
                   "graph_gat": "GAT", "morgan_fp": "Morgan FP"}

    n_repr = len(reprs_to_plot)
    fig, axes = plt.subplots(1, n_repr, figsize=(4 * n_repr, 4), sharey=False)
    if n_repr == 1:
        axes = [axes]

    for ax, r in zip(axes, reprs_to_plot):
        x = merged["max_train_sim"].values
        y = merged[f"pct_{r}"].values
        is_cocktail = merged["is_cocktail"].values.astype(bool)

        # Scatter: cocktail vs non-cocktail
        ax.scatter(x[~is_cocktail], y[~is_cocktail],
                   color=colors_repr[r], s=60, zorder=4, label="Standard drug")
        ax.scatter(x[is_cocktail], y[is_cocktail],
                   color=colors_repr[r], s=60, marker="^", edgecolors="black",
                   linewidth=0.8, zorder=5, label="Cocktail (Lenuzza)")

        # Annotate
        for _, row in merged.iterrows():
            ax.annotate(row["drug_norm"], (row["max_train_sim"], row[f"pct_{r}"]),
                        fontsize=6.5, xytext=(3, 3), textcoords="offset points")

        # Trend line (all)
        mask = np.isfinite(x) & np.isfinite(y)
        if mask.sum() >= 3:
            z = np.polyfit(x[mask], y[mask], 1)
            xr = np.linspace(x[mask].min(), x[mask].max(), 100)
            ax.plot(xr, np.polyval(z, xr), color="gray", linestyle="--", linewidth=1, alpha=0.7)
            r_val, p_val = pearsonr(x[mask], y[mask])
            rho, rho_p = spearmanr(x[mask], y[mask])
            ax.set_title(f"{labels_repr[r]}\nPearson r={r_val:.2f} (p={p_val:.3f})"
                         f"  Spearman ρ={rho:.2f}", fontsize=9)

        ax.axhline(0, color="black", linewidth=0.8, linestyle="-", alpha=0.5)
        ax.set_xlabel("Max Tanimoto similarity to training drugs")
        ax.set_ylabel("% RMSE change vs no_mol")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=7, loc="best")

    fig.suptitle("LODO Improvement vs Structural Similarity to Training Drugs",
                 fontsize=11, y=1.02)
    fig.tight_layout()
    path = FIG_DIR / "fig_tanimoto_vs_lodo.pdf"
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(str(path).replace(".pdf", ".png"), bbox_inches="tight", dpi=200)
    print(f"[tanimoto] Scatter → {path}")
    plt.close(fig)

    # Print summary
    print("\n[tanimoto] === Max-train-similarity + LODO deltas ===")
    cols = ["drug_norm", "max_train_sim", "is_cocktail"] + [f"pct_{r}" for r in reprs_to_plot]
    print(merged[cols].sort_values("max_train_sim", ascending=False).to_string(index=False))

    return sim_df


def main():
    drugs = sorted(DRUG_SMILES.keys())
    print(f"[tanimoto] {len(drugs)} drugs: {drugs}")

    # Compute matrix
    mat = compute_tanimoto_matrix(drugs, DRUG_SMILES)
    sim_df = pd.DataFrame(mat, index=drugs, columns=drugs)
    sim_df.to_csv(LODO_DIR / "tanimoto_matrix.csv")
    print("[tanimoto] Matrix saved.")

    # Print top pairs
    print("\n[tanimoto] === Most similar pairs ===")
    pairs = []
    for i, d1 in enumerate(drugs):
        for j, d2 in enumerate(drugs):
            if j > i:
                pairs.append((d1, d2, mat[i, j]))
    pairs.sort(key=lambda x: -x[2])
    for d1, d2, v in pairs[:10]:
        print(f"  {d1:25s} — {d2:25s} : {v:.3f}")

    print("\n[tanimoto] === Least similar pairs ===")
    for d1, d2, v in pairs[-5:]:
        print(f"  {d1:25s} — {d2:25s} : {v:.3f}")

    # Figures
    fig_heatmap(drugs, mat)

    # Load per-drug pivot
    pivot_path = LODO_DIR / "lodo_per_drug_pivot.csv"
    per_drug_pivot = pd.read_csv(pivot_path) if pivot_path.exists() else None

    sim_full = fig_similarity_vs_improvement(drugs, mat, per_drug_pivot)
    sim_full.to_csv(LODO_DIR / "tanimoto_train_sim.csv", index=False)

    print(f"\n[tanimoto] Done. Figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
