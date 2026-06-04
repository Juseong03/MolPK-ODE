"""
Publication-quality visualizations for LODO results.

Figures generated:
  Fig 1: Macro RMSE bar chart (all mol_repr + empirical_pk + error bars)
  Fig 2: Per-drug RMSE heatmap (% change vs no_mol)
  Fig 3: Example concentration-time curves (digoxin, theophylline, rifampicin)
  Fig 4: NCA Cmax GMFE bar chart

Usage:
  python scripts/plot_lodo_results.py
  python scripts/plot_lodo_results.py --figs 1 2   # specific figures
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LODO_DIR = PROJECT_ROOT / "results" / "pk_lodo"
LODO_ARCHIVE_RAW_DIR = PROJECT_ROOT / "archive" / "20260520_results_cleanup" / "results_pk_lodo_raw"
FIG_DIR = PROJECT_ROOT / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

DRUG_DISPLAY = {
    "lenuzza2016_caffeine": "caffeine",
    "lenuzza2016_dextromethorphan": "dextromethorphan",
    "lenuzza2016_digoxin": "digoxin",
    "lenuzza2016_midazolam": "midazolam",
    "lenuzza2016_paracetamol": "paracetamol",
}

# Ordered display labels and colors
REPR_ORDER = ["chemberta", "graph_gcn", "graph_gat", "no_mol", "empirical_pk", "morgan_fp", "rdkit_desc"]
REPR_LABELS = {
    "chemberta": "ChemBERTa\n(pretrained)",
    "graph_gcn": "GCN\n(scratch)",
    "graph_gat": "GAT\n(scratch)",
    "no_mol": "No-mol\n(baseline)",
    "empirical_pk": "Empirical\n1-cmt PK",
    "morgan_fp": "Morgan FP",
    "rdkit_desc": "RDKit Desc",
}
REPR_COLORS = {
    "chemberta": "#2563eb",
    "graph_gcn": "#16a34a",
    "graph_gat": "#86efac",
    "no_mol": "#6b7280",
    "empirical_pk": "#9ca3af",
    "morgan_fp": "#dc2626",
    "rdkit_desc": "#f97316",
}


def load_prediction_file(mol_repr: str, seed: int = 1) -> pd.DataFrame | None:
    candidates = [
        LODO_DIR / f"lodo_predictions_{mol_repr}_resmlp_seed{seed}.csv",
        LODO_ARCHIVE_RAW_DIR / f"lodo_predictions_{mol_repr}_resmlp_seed{seed}.csv",
    ]
    for path in candidates:
        if path.exists():
            df = pd.read_csv(path)
            df["test_drug"] = df["test_drug"].map(lambda x: DRUG_DISPLAY.get(x, x))
            return df
    return None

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


def load_neural_per_seed() -> pd.DataFrame:
    """Load per-seed macro RMSE for neural models."""
    dfs = []
    for f in sorted(LODO_DIR.glob("lodo_results_*.csv")):
        if "empirical" in f.name:
            continue
        df = pd.read_csv(f)
        df["test_drug"] = df["test_drug"].map(lambda x: DRUG_DISPLAY.get(x, x))
        dfs.append(df)
    if not dfs:
        return pd.DataFrame()
    combined = pd.concat(dfs, ignore_index=True)
    return (combined.groupby(["mol_repr", "seed"])["test_rmse"]
            .mean().reset_index().rename(columns={"test_rmse": "macro_rmse"}))


def load_empirical() -> float | None:
    f = LODO_DIR / "lodo_results_empirical_pk_seed1.csv"
    if not f.exists():
        return None
    return pd.read_csv(f)["test_rmse"].mean()


def load_per_drug_pivot() -> pd.DataFrame | None:
    f = LODO_DIR / "lodo_per_drug_pivot.csv"
    return pd.read_csv(f) if f.exists() else None


# ─── Figure 1: Macro RMSE bar chart ──────────────────────────────────────────

def fig1_macro_rmse():
    per_seed = load_neural_per_seed()
    if per_seed.empty:
        print("[fig1] No data"); return

    summary = (per_seed.groupby("mol_repr")["macro_rmse"]
               .agg(["mean", "std"]).reset_index())
    emp_rmse = load_empirical()

    fig, ax = plt.subplots(figsize=(7, 4))

    # Collect bars in REPR_ORDER
    bars = []
    for r in REPR_ORDER:
        if r == "empirical_pk":
            if emp_rmse is not None:
                bars.append((r, emp_rmse, 0.0))
            continue
        row = summary[summary["mol_repr"] == r]
        if row.empty:
            continue
        bars.append((r, float(row["mean"].iloc[0]), float(row["std"].iloc[0])))

    labels = [REPR_LABELS.get(b[0], b[0]) for b in bars]
    means = [b[1] for b in bars]
    stds = [b[2] for b in bars]
    colors = [REPR_COLORS.get(b[0], "#888") for b in bars]

    x = np.arange(len(bars))
    yerr_vals = [s if (s > 0 and np.isfinite(s)) else np.nan for s in stds]
    rects = ax.bar(x, means, width=0.6, color=colors, edgecolor="white", linewidth=0.5,
                   yerr=yerr_vals,
                   error_kw=dict(ecolor="black", capsize=3, elinewidth=1.2))

    # Annotate values
    no_mol_rmse = next((b[1] for b in bars if b[0] == "no_mol"), None)
    for rect, (r, m, s) in zip(rects, bars):
        ax.text(rect.get_x() + rect.get_width() / 2, m + 0.05,
                f"{m:.3f}", ha="center", va="bottom", fontsize=7.5)
        if no_mol_rmse and r != "no_mol" and r != "empirical_pk":
            pct = 100 * (m - no_mol_rmse) / no_mol_rmse
            col = "#1d4ed8" if pct < 0 else "#b91c1c"
            ax.text(rect.get_x() + rect.get_width() / 2, m + 0.25,
                    f"{pct:+.1f}%", ha="center", va="bottom", fontsize=7,
                    color=col, fontweight="bold")

    # no_mol reference line
    if no_mol_rmse:
        ax.axhline(no_mol_rmse, color="#6b7280", linestyle="--", linewidth=1, alpha=0.7,
                   label=f"No-mol baseline ({no_mol_rmse:.3f})")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Macro RMSE (log₁ₚ space)")
    ax.set_title("LODO Macro RMSE by Molecular Representation (14 drugs, 5 seeds)")
    ax.set_ylim(0, max(means) * 1.3)
    ax.legend(loc="upper right", framealpha=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path = FIG_DIR / "fig1_lodo_macro_rmse.pdf"
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(str(path).replace(".pdf", ".png"), bbox_inches="tight", dpi=200)
    print(f"[fig1] Saved → {path}")
    plt.close(fig)


# ─── Figure 2: Per-drug heatmap (% change vs no_mol) ─────────────────────────

def fig2_per_drug_heatmap():
    pivot = load_per_drug_pivot()
    if pivot is None:
        print("[fig2] No per-drug pivot"); return

    pivot = pivot.set_index("test_drug")
    # Columns: mol_repr names; find available
    repr_cols = [r for r in ["chemberta", "graph_gcn", "graph_gat", "morgan_fp", "rdkit_desc"]
                 if r in pivot.columns and "no_mol" in pivot.columns]
    if not repr_cols:
        print("[fig2] Missing columns"); return

    # Compute % change vs no_mol
    pct = pd.DataFrame(index=pivot.index)
    for r in repr_cols:
        pct[r] = 100 * (pivot[r] - pivot["no_mol"]) / pivot["no_mol"]

    # Sort drugs by ChemBERTa improvement
    sort_col = "chemberta" if "chemberta" in pct.columns else repr_cols[0]
    pct = pct.sort_values(sort_col)

    col_labels = [REPR_LABELS.get(c, c).replace("\n", " ") for c in repr_cols]

    fig, ax = plt.subplots(figsize=(len(repr_cols) * 1.4 + 1.5, len(pct) * 0.45 + 1.2))
    mat = pct.values
    vmax = min(80, np.nanpercentile(np.abs(mat), 95))
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")

    ax.set_xticks(range(len(repr_cols)))
    ax.set_xticklabels(col_labels, rotation=30, ha="right")
    ax.set_yticks(range(len(pct)))
    ax.set_yticklabels(pct.index)

    # Annotate cells
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if np.isnan(v):
                continue
            txt = f"{v:+.0f}%"
            tc = "white" if abs(v) > vmax * 0.5 else "black"
            ax.text(j, i, txt, ha="center", va="center", fontsize=7.5, color=tc)

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("% change vs no_mol")
    ax.set_title("Per-drug RMSE change vs no_mol (blue = better, red = worse)")
    fig.tight_layout()
    path = FIG_DIR / "fig2_lodo_per_drug_heatmap.pdf"
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(str(path).replace(".pdf", ".png"), bbox_inches="tight", dpi=200)
    print(f"[fig2] Saved → {path}")
    plt.close(fig)


# ─── Figure 3: Example concentration-time curves ─────────────────────────────

def fig3_example_curves():
    focal_drugs = ["digoxin", "theophylline", "rifampicin"]
    focal_reprs = ["chemberta", "graph_gcn", "no_mol"]
    repr_style = {"chemberta": ("blue", "-"), "graph_gcn": ("green", "--"), "no_mol": ("gray", ":")}

    # Load predictions (seed 1 only)
    pred_dfs = {}
    for r in focal_reprs:
        df = load_prediction_file(r, seed=1)
        if df is not None:
            pred_dfs[r] = df

    if not pred_dfs:
        print("[fig3] No prediction files"); return

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))

    for ax, drug in zip(axes, focal_drugs):
        # Pick first subject from ChemBERTa predictions
        ref_df = pred_dfs.get("chemberta", next(iter(pred_dfs.values())))
        subj_df = ref_df[ref_df["test_drug"] == drug]
        if subj_df.empty:
            ax.set_title(drug); continue

        # Pick subject with most timepoints (t >= 0)
        best_subj = (subj_df[subj_df["time"] >= 0]
                     .groupby("global_subject_id").size()
                     .idxmax())
        t_obs = (subj_df[(subj_df["global_subject_id"] == best_subj) & (subj_df["time"] >= 0)]
                 ["time"].sort_values().values)

        # Plot observed
        y_true = (subj_df[(subj_df["global_subject_id"] == best_subj) & (subj_df["time"] >= 0)]
                  .sort_values("time")["y_true"].values)
        ax.plot(t_obs, y_true, "ko", markersize=3, label="Observed", zorder=5)

        # Plot each repr's prediction
        for r, (col, ls) in repr_style.items():
            df_r = pred_dfs.get(r)
            if df_r is None:
                continue
            sub = (df_r[(df_r["test_drug"] == drug) &
                        (df_r["global_subject_id"] == best_subj) &
                        (df_r["time"] >= 0)]
                   .sort_values("time"))
            if sub.empty:
                continue
            ax.plot(sub["time"], sub["y_pred"], color=col, linestyle=ls, linewidth=1.5,
                    label=REPR_LABELS.get(r, r).replace("\n", " "))

        ax.set_title(drug.capitalize())
        ax.set_xlabel("Time (h)")
        if ax == axes[0]:
            ax.set_ylabel("log₁ₚ(Concentration)")
        ax.spines[["top", "right"]].set_visible(False)

    # Shared legend
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.05),
               framealpha=0.8)
    fig.suptitle("Example Concentration-Time Predictions (Seed 1, Single Subject)", y=1.02)
    fig.tight_layout()
    path = FIG_DIR / "fig3_example_curves.pdf"
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(str(path).replace(".pdf", ".png"), bbox_inches="tight", dpi=200)
    print(f"[fig3] Saved → {path}")
    plt.close(fig)


# ─── Figure 4: Multi-patient curve panels across representative datasets ─────

def fig4_multi_patient_examples():
    focal_drugs = ["digoxin", "theophylline", "rifampicin", "warfarin"]
    focal_reprs = ["chemberta", "graph_gcn", "no_mol"]
    repr_style = {"chemberta": ("#2563eb", "-"), "graph_gcn": ("#16a34a", "--"), "no_mol": ("#6b7280", ":")}

    pred_dfs = {}
    for r in focal_reprs:
        df = load_prediction_file(r, seed=1)
        if df is not None:
            pred_dfs[r] = df
    if not pred_dfs:
        print("[fig4] No prediction files"); return

    ref_df = pred_dfs.get("chemberta", next(iter(pred_dfs.values())))
    fig, axes = plt.subplots(len(focal_drugs), 3, figsize=(12, 9), sharex=False, sharey=False)

    for row_idx, drug in enumerate(focal_drugs):
        subj_df = ref_df[(ref_df["test_drug"] == drug) & (ref_df["time"] >= 0)].copy()
        if subj_df.empty:
            for ax in axes[row_idx]:
                ax.set_axis_off()
            continue

        subject_order = (subj_df.groupby("global_subject_id").size()
                         .sort_values(ascending=False)
                         .index.tolist()[:3])
        while len(subject_order) < 3:
            subject_order.append(None)

        for col_idx, subject_id in enumerate(subject_order):
            ax = axes[row_idx, col_idx]
            if subject_id is None:
                ax.set_axis_off()
                continue

            ref_sub = (subj_df[subj_df["global_subject_id"] == subject_id]
                       .sort_values("time"))
            ax.plot(ref_sub["time"], ref_sub["y_true"], "ko", markersize=2.5, label="Observed", zorder=5)

            for r, (col, ls) in repr_style.items():
                df_r = pred_dfs.get(r)
                if df_r is None:
                    continue
                sub = (df_r[(df_r["test_drug"] == drug) &
                            (df_r["global_subject_id"] == subject_id) &
                            (df_r["time"] >= 0)]
                       .sort_values("time"))
                if sub.empty:
                    continue
                ax.plot(sub["time"], sub["y_pred"], color=col, linestyle=ls, linewidth=1.25,
                        label=REPR_LABELS.get(r, r).replace("\n", " "))

            if row_idx == 0:
                ax.set_title(f"Subject {col_idx + 1}")
            if col_idx == 0:
                ax.set_ylabel(f"{drug}\nlog₁ₚ(Conc.)")
            ax.set_xlabel("Time (h)")
            ax.spines[["top", "right"]].set_visible(False)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.01), framealpha=0.8)
    fig.suptitle("Multi-Patient Concentration-Time Predictions Across Representative Held-Out Drugs", y=0.995)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    path = FIG_DIR / "fig4_multi_patient_examples.pdf"
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(str(path).replace(".pdf", ".png"), bbox_inches="tight", dpi=200)
    print(f"[fig4] Saved → {path}")
    plt.close(fig)


# ─── Figure 5: NCA Cmax GMFE bar chart ───────────────────────────────────────

def fig5_nca_cmax():
    f = LODO_DIR / "lodo_nca_summary.csv"
    if not f.exists():
        print("[fig5] No NCA summary"); return
    nca = pd.read_csv(f)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    order = [r for r in REPR_ORDER if r in nca["mol_repr"].values and r != "empirical_pk"]
    vals = [nca.loc[nca["mol_repr"] == r, "cmax_gmfe_mean"].values[0] for r in order]
    errs = [nca.loc[nca["mol_repr"] == r, "cmax_gmfe_std"].values[0] for r in order]
    colors = [REPR_COLORS.get(r, "#888") for r in order]
    labels = [REPR_LABELS.get(r, r).replace("\n", " ") for r in order]

    x = np.arange(len(order))
    ax.bar(x, vals, width=0.6, color=colors, edgecolor="white",
           yerr=[e if not np.isnan(e) else 0 for e in errs],
           error_kw=dict(ecolor="black", capsize=3, elinewidth=1.2))

    no_mol_val = nca.loc[nca["mol_repr"] == "no_mol", "cmax_gmfe_mean"].values
    if len(no_mol_val):
        ax.axhline(no_mol_val[0], color="#6b7280", linestyle="--", linewidth=1, alpha=0.7)

    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Cmax GMFE (lower = better)")
    ax.set_title("NCA Cmax Geometric Mean Fold Error (LODO, 14 drugs)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path = FIG_DIR / "fig5_nca_cmax_gmfe.pdf"
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(str(path).replace(".pdf", ".png"), bbox_inches="tight", dpi=200)
    print(f"[fig5] Saved → {path}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--figs", nargs="*", type=int, default=[1, 2, 3, 4, 5])
    args = parser.parse_args()

    fns = {1: fig1_macro_rmse, 2: fig2_per_drug_heatmap,
           3: fig3_example_curves, 4: fig4_multi_patient_examples, 5: fig5_nca_cmax}
    for i in args.figs:
        if i in fns:
            fns[i]()
    print(f"\n[plot] All figures saved to {FIG_DIR}")


if __name__ == "__main__":
    main()
