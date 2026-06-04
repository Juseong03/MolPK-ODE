from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_CSV = PROJECT_ROOT / "results" / "pk_primary_comparison" / "pk_primary_macro_summary.csv"
FIG_DIR = PROJECT_ROOT / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ORDER = [
    "molpkode_gat",
    "molpkode_gcn",
    "no_mol_pk",
    "pksmart_like",
    "dose_mlp",
    "morgan_mlp",
    "deep_compartment_like",
    "jia_hierarchical_like",
    "deepct_like",
]

MODEL_LABELS = {
    "molpkode_gat": "MolConcODE GAT",
    "molpkode_gcn": "MolConcODE GCN",
    "no_mol_pk": "No-mol PK\nno_mol",
    "pksmart_like": "PKSmart-like",
    "dose_mlp": "Dose-MLP",
    "morgan_mlp": "Morgan-MLP",
    "deep_compartment_like": "Deep-\ncompartment",
    "jia_hierarchical_like": "Jia-like",
    "deepct_like": "DeepCt-like",
}

MODEL_COLORS = {
    "molpkode_gat": "#2563eb",
    "molpkode_gcn": "#16a34a",
    "no_mol_pk": "#6b7280",
    "pksmart_like": "#f59e0b",
    "dose_mlp": "#f97316",
    "morgan_mlp": "#dc2626",
    "deep_compartment_like": "#a855f7",
    "jia_hierarchical_like": "#7c3aed",
    "deepct_like": "#9333ea",
}

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 150,
})


def main() -> None:
    df = pd.read_csv(INPUT_CSV)
    df = df.set_index("model").loc[MODEL_ORDER].reset_index()

    means = df["macro_rmse_mean"].to_numpy()
    labels = [MODEL_LABELS.get(m, m) for m in df["model"]]
    colors = [MODEL_COLORS.get(m, "#888888") for m in df["model"]]
    x = np.arange(len(df))

    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.bar(x, means, color=colors, edgecolor="white", linewidth=0.6)

    baseline = float(df.loc[df["model"] == "no_mol_pk", "macro_rmse_mean"].iloc[0])
    ax.axhline(baseline, color="#6b7280", linestyle="--", linewidth=1.0, alpha=0.8)
    ax.text(len(df) - 0.2, baseline + 0.02, f"No-mol PK baseline = {baseline:.3f}",
            ha="right", va="bottom", fontsize=8, color="#4b5563")

    for bar, (_, row) in zip(bars, df.iterrows()):
        y = float(row["macro_rmse_mean"])
        ax.text(bar.get_x() + bar.get_width() / 2, y + 0.02, f"{y:.3f}",
                ha="center", va="bottom", fontsize=7.5)
        if row["model"] != "no_mol_pk":
            pct = 100.0 * (y - baseline) / baseline
            color = "#1d4ed8" if pct < 0 else "#b91c1c"
            ax.text(bar.get_x() + bar.get_width() / 2, y + 0.10, f"{pct:+.1f}%",
                    ha="center", va="bottom", fontsize=7, color=color, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Macro RMSE")
    ax.set_title("In-distribution PK Benchmark Across 9 Drugs")
    ax.set_ylim(0, max(means) * 1.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()

    pdf_path = FIG_DIR / "fig0_pk_primary_macro_rmse.pdf"
    png_path = FIG_DIR / "fig0_pk_primary_macro_rmse.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight", dpi=200)
    print(f"Saved: {pdf_path}")
    print(f"Saved: {png_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
