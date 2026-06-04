"""
PK Insights Visualization
=========================
1. Per-drug ke and Vd predictions from ConcentrationODE
   (shows molecular embedding → drug-specific PK parameters)
2. Concentration-time curve: model predictions vs observations
   (shows ODE captures pharmacokinetic shape)

Usage:
    python scripts/visualize_pk_insights.py --device cuda
    python scripts/visualize_pk_insights.py --device cpu --epochs 40
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from experiments.train_molpkode import (
    MultiTaskModel, load_pooled, prepare, evaluate, metrics,
    TASK_TO_ID,
)

# Known human PK half-lives (hours) for reference
# Source: standard pharmacology references
KNOWN_HALFLIFE = {
    "remifentanil":   0.17,   # ~10 min
    "ciprofloxacin":  4.0,
    "moxifloxacin":   12.0,
    "theophylline":   8.0,
    "warfarin":       40.0,
    "bedaquiline":    3600.0, # ~5 months
}

DRUG_COLORS = {
    "bedaquiline":   "#1f77b4",
    "ciprofloxacin": "#ff7f0e",
    "moxifloxacin":  "#2ca02c",
    "remifentanil":  "#d62728",
    "theophylline":  "#9467bd",
    "warfarin":      "#8c564b",
}


def build_args(device: str, epochs: int, seed: int = 1):
    import argparse
    args = argparse.Namespace(
        data_path=str(PROJECT_ROOT / "data" / "model_datasets" / "pooled" /
                      "pkpd_pooled_with_mol_optional.csv"),
        datasets=None,
        tasks=["pk"],
        target="target_log_dv",
        target_scaling="dataset_task",
        include_dataset_indicator=True,
        include_drug_indicator=False,
        include_dose_history=True,
        dose_windows=[24.0, 48.0, 72.0, 168.0],
        molecular_mode="optional_graph",
        no_mol_embedding="learned",
        dynamics_mode="physics",
        use_film=True,
        graph_encoder="gcn",
        graph_dim=32,
        graph_hidden=16,
        graph_heads=2,
        hidden=128,
        depth=2,
        dropout=0.1,
        n_heads=4,
        num_experts=4,
        n_euler_steps=20,
        physics_lambda_init=0.8,
        lr=1e-3,
        weight_decay=1e-4,
        batch_size=512,
        epochs=epochs,
        patience=10,
        test_size=0.2,
        val_size=0.2,
        train_fraction=1.0,
        min_rows=25,
        seed=seed,
        device=device,
        encoders=["resmlp"],
        modes=["multi_task"],
        save_predictions=True,
        graph_tensors=[],
    )
    return args


def train_model(args):
    """Train a model and return (model, data, predictions_df)."""
    from experiments.train_molpkode import (
        load_pooled, prepare, train, evaluate,
        inverse_target, metrics,
    )
    print(f"  Loading data...")
    df = load_pooled(args)
    print(f"  Preparing (seed={args.seed}, features)...")
    data = prepare(df, args, args.target)
    print(f"  Training (epochs={args.epochs})...")
    device = torch.device(args.device)
    model = MultiTaskModel("resmlp", len(data.features), data.features, data.graph_tensors, args)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loader = DataLoader(
        TensorDataset(data.x_train, data.y_train, data.t_train, data.g_train,
                      data.tau_train, data.tau_dose_train),
        batch_size=min(args.batch_size, len(data.x_train)), shuffle=True,
    )
    best_state, best_val = None, float("inf")
    patience_left = args.patience
    for epoch in range(args.epochs):
        model.train()
        for xb, yb, tb, gb, taub, tdoseb in loader:
            xb, yb, tb, gb, taub, tdoseb = (
                xb.to(device), yb.to(device), tb.to(device),
                gb.to(device), taub.to(device), tdoseb.to(device),
            )
            opt.zero_grad()
            F.mse_loss(model(xb, gb, tb, taub, tdoseb), yb).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        true, pred, _, _ = evaluate(model, data, "val", device, True)
        val_rmse = metrics(true, pred)["rmse"]
        if val_rmse < best_val - 1e-8:
            best_val = val_rmse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_left = args.patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break
        if (epoch + 1) % 10 == 0:
            print(f"    epoch {epoch+1}: val RMSE = {val_rmse:.4f}")
    if best_state:
        model.load_state_dict(best_state)
    true_test, pred_test, _, meta_test = evaluate(model, data, "test", device, True)
    print(f"  Test macro RMSE: {metrics(true_test, pred_test)['rmse']:.4f}")
    return model, data, df


# ─────────────────────────────────────────────────────────────
# 1.  ke / Vd per drug
# ─────────────────────────────────────────────────────────────

def extract_pk_params(model, data, df, device):
    """Extract ke and Vd predicted by ConcentrationODE for each unique drug."""
    from experiments.train_molpkode import validate_smiles
    from utils.graph_utils import smiles_to_graph

    has_smiles = (
        df["smiles_for_model"].notna()
        & df["smiles_for_model"].astype(str).str.strip().ne("")
        & df["smiles_for_model"].astype(str).ne("nan")
    )
    drug_smiles = (
        df[has_smiles][["drug", "smiles_for_model"]]
        .drop_duplicates("drug")
        .sort_values("drug")
        .reset_index(drop=True)
    )

    model.eval()
    conc_ode = model.conc_ode
    graph_encoder = model.graph_encoder
    no_mol_emb = model.no_mol_embedding

    results = []
    for _, row in drug_smiles.iterrows():
        smiles = str(row["smiles_for_model"])
        try:
            nodes, adj = smiles_to_graph(smiles)
            mol_emb = graph_encoder.forward_one(nodes, adj, device).unsqueeze(0)
        except Exception:
            continue
        with torch.no_grad():
            ke = conc_ode.ke_net(mol_emb).squeeze().item()
            log_vd = conc_ode.log_Vd_net(mol_emb).squeeze().item()
            vd = math.exp(log_vd)
        results.append({"drug": row["drug"], "ke_pred": ke, "Vd_pred": vd})

    return pd.DataFrame(results)


def plot_ke_vd(params_df: pd.DataFrame, out_dir: Path, lambda_physics: float):
    """Bar charts: predicted ke and Vd per drug, with reference half-life ordering."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(
        f"ConcentrationODE: Drug-specific PK Parameters from Molecular Structure\n"
        f"(λ_physics = {lambda_physics:.2f}  ·  ke predicted by ke_net(mol_emb))",
        fontsize=11, y=1.01,
    )

    # Sort by known half-life (fastest → slowest, i.e., largest → smallest ke)
    known_order = sorted(
        KNOWN_HALFLIFE.keys(),
        key=lambda d: KNOWN_HALFLIFE[d],   # ascending half-life = descending ke
    )
    df = params_df.copy()
    df = df[df["drug"].isin(known_order)].copy()
    df["ke_pred_norm"] = df["ke_pred"] / df["ke_pred"].max()  # normalise for display
    df["halflife_known"] = df["drug"].map(lambda d: KNOWN_HALFLIFE.get(d, np.nan))
    df = df.sort_values("halflife_known")   # fast → slow (high ke → low ke)

    colors = [DRUG_COLORS.get(d, "#888888") for d in df["drug"]]

    # Panel A: predicted ke
    ax = axes[0]
    bars = ax.barh(df["drug"], df["ke_pred_norm"], color=colors, edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Predicted ke  (normalised)", fontsize=10)
    ax.set_title("A.  Predicted elimination rate (ke)\nSorted by known half-life (fast → slow)", fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.15)
    for bar, val in zip(bars, df["ke_pred"]):
        ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=8)

    # Panel B: predicted Vd (log scale)
    ax2 = axes[1]
    vd_vals = df["Vd_pred"].values
    ax2.barh(df["drug"], vd_vals, color=colors, edgecolor="white", linewidth=0.5)
    ax2.set_xlabel("Predicted Vd  (normalised concentration units)", fontsize=10)
    ax2.set_title("B.  Predicted volume of distribution (Vd)\nSorted by known half-life (fast → slow)", fontsize=9)
    ax2.invert_yaxis()
    for bar, val in zip(ax2.patches, vd_vals):
        ax2.text(bar.get_width() * 1.02, bar.get_y() + bar.get_height() / 2,
                 f"{val:.3f}", va="center", fontsize=8)

    # Reference legend
    ref_text = "\n".join([
        f"{d}: t½ ≈ {KNOWN_HALFLIFE[d]:.1f}h"
        for d in df["drug"] if d in KNOWN_HALFLIFE
    ])
    fig.text(0.5, -0.04, f"Known half-lives (reference):  {ref_text.replace(chr(10), '   |   ')}",
             ha="center", fontsize=7.5, color="gray")

    plt.tight_layout()
    out_path = out_dir / "fig_ke_vd_per_drug.pdf"
    plt.savefig(out_path, bbox_inches="tight", dpi=150)
    out_path_png = out_dir / "fig_ke_vd_per_drug.png"
    plt.savefig(out_path_png, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"  Saved: {out_path.relative_to(PROJECT_ROOT)}")
    return df


# ─────────────────────────────────────────────────────────────
# 2.  Concentration-time curves
# ─────────────────────────────────────────────────────────────

def get_predictions_with_time(model, data, df, device):
    """Return test predictions merged with time and drug info."""
    from experiments.train_molpkode import inverse_target

    x = data.x_test
    g = data.g_test
    t = data.t_test
    tau = data.tau_test
    tau_dose = data.tau_dose_test
    meta = data.meta_test

    model.eval()
    with torch.no_grad():
        pred_scaled = model(
            x.to(device), g.to(device), t.to(device), tau.to(device), tau_dose.to(device)
        ).cpu().numpy()

    y_true = inverse_target(data.y_test.numpy(), meta, data.target_stats, data.global_target_stats)
    y_pred = inverse_target(pred_scaled, meta, data.target_stats, data.global_target_stats)

    result = meta[["dataset", "drug", "task_label", "global_subject_id", "time"]].copy().reset_index(drop=True)
    result["y_true"] = y_true
    result["y_pred"] = y_pred
    return result


def plot_concentration_curves(pred_df: pd.DataFrame, out_dir: Path, n_subjects: int = 3):
    """
    For each drug with sufficient test subjects, plot observed vs predicted
    concentration-time profiles (in log space, as trained).
    """
    pk_df = pred_df[pred_df["task_label"] == "pk"].copy()
    pk_df["time"] = pd.to_numeric(pk_df["time"], errors="coerce")
    pk_df = pk_df.dropna(subset=["time", "y_true", "y_pred"])

    drugs_available = pk_df["drug"].value_counts()
    # Only drugs with molecular info (SMILES) and enough observations
    target_drugs = [d for d in KNOWN_HALFLIFE if d in drugs_available.index
                    and drugs_available[d] >= 20]

    if not target_drugs:
        target_drugs = list(drugs_available.head(4).index)

    n_drugs = len(target_drugs)
    if n_drugs == 0:
        print("  No suitable drugs for concentration curve plot.")
        return

    fig, axes = plt.subplots(1, n_drugs, figsize=(5 * n_drugs, 4.5), sharey=False)
    if n_drugs == 1:
        axes = [axes]

    for ax, drug in zip(axes, target_drugs):
        drug_df = pk_df[pk_df["drug"] == drug].sort_values("time")
        color = DRUG_COLORS.get(drug, "#555")

        # Pick up to n_subjects individual subjects
        subjects = drug_df["global_subject_id"].unique()
        chosen = subjects[:n_subjects]

        for i, subj in enumerate(chosen):
            s = drug_df[drug_df["global_subject_id"] == subj].sort_values("time")
            alpha_obs = 0.85 if i == 0 else 0.55
            lw = 1.5 if i == 0 else 1.0
            ax.scatter(s["time"], s["y_true"], color=color, s=25, alpha=alpha_obs,
                       zorder=3, label="Observed" if i == 0 else None)
            ax.plot(s["time"], s["y_pred"], color=color, lw=lw, alpha=alpha_obs,
                    linestyle="--", label="Predicted" if i == 0 else None)

        # Mean curve over all test subjects
        mean_by_time = drug_df.groupby("time")[["y_true", "y_pred"]].mean().reset_index()
        ax.plot(mean_by_time["time"], mean_by_time["y_true"], color="black",
                lw=2.0, alpha=0.7, label="Mean observed")
        ax.plot(mean_by_time["time"], mean_by_time["y_pred"], color="black",
                lw=2.0, alpha=0.7, linestyle=":", label="Mean predicted")

        hl = KNOWN_HALFLIFE.get(drug)
        hl_str = f"  (t½≈{hl:.0f}h)" if hl else ""
        ax.set_title(f"{drug}{hl_str}", fontsize=10)
        ax.set_xlabel("Time (h)", fontsize=9)
        ax.set_ylabel("log(Concentration)", fontsize=9)
        rmse = metrics(drug_df["y_true"].values, drug_df["y_pred"].values)["rmse"]
        ax.text(0.97, 0.97, f"RMSE={rmse:.3f}", transform=ax.transAxes,
                ha="right", va="top", fontsize=8, color="gray")
        ax.legend(fontsize=7, loc="upper right")
        ax.grid(alpha=0.25)

    fig.suptitle("Concentration-Time Profiles: Observed vs MolConcODE Prediction", fontsize=11)
    plt.tight_layout()
    out_path = out_dir / "fig_concentration_curves.pdf"
    plt.savefig(out_path, bbox_inches="tight", dpi=150)
    out_path_png = out_dir / "fig_concentration_curves.png"
    plt.savefig(out_path_png, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"  Saved: {out_path.relative_to(PROJECT_ROOT)}")


def plot_ke_vs_known_halflife(params_df: pd.DataFrame, out_dir: Path):
    """Scatter: predicted ke vs known half-life (should be anti-correlated)."""
    df = params_df.copy()
    df["halflife_known"] = df["drug"].map(lambda d: KNOWN_HALFLIFE.get(d, np.nan))
    df = df.dropna(subset=["halflife_known"]).copy()
    if len(df) < 3:
        return

    fig, ax = plt.subplots(figsize=(5, 4))
    for _, row in df.iterrows():
        color = DRUG_COLORS.get(row["drug"], "#888")
        ax.scatter(row["halflife_known"], row["ke_pred"], color=color, s=80, zorder=3)
        ax.annotate(row["drug"], (row["halflife_known"], row["ke_pred"]),
                    xytext=(4, 4), textcoords="offset points", fontsize=7)

    # Fit log-log regression
    log_hl = np.log(df["halflife_known"].values)
    log_ke = np.log(df["ke_pred"].values + 1e-9)
    if len(log_hl) >= 3:
        coeffs = np.polyfit(log_hl, log_ke, 1)
        x_fit = np.linspace(log_hl.min(), log_hl.max(), 50)
        y_fit = np.polyval(coeffs, x_fit)
        ax.plot(np.exp(x_fit), np.exp(y_fit), "k--", lw=1, alpha=0.5, label="log-log fit")
        corr = np.corrcoef(log_hl, log_ke)[0, 1]
        ax.text(0.05, 0.95, f"r = {corr:.2f} (log-log)", transform=ax.transAxes,
                fontsize=9, va="top")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Known half-life (h, log scale)", fontsize=10)
    ax.set_ylabel("Predicted ke (log scale)", fontsize=10)
    ax.set_title("Predicted ke vs Known Half-life\n(ke ∝ 1/t½ expected)", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    out_path = out_dir / "fig_ke_vs_halflife.pdf"
    plt.savefig(out_path, bbox_inches="tight", dpi=150)
    out_path_png = out_dir / "fig_ke_vs_halflife.png"
    plt.savefig(out_path_png, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"  Saved: {out_path.relative_to(PROJECT_ROOT)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out-dir", default="results/pk_visualizations")
    args_cli = parser.parse_args()

    out_dir = PROJECT_ROOT / args_cli.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== MolPK-ODE Visualization ===")
    print(f"Device: {args_cli.device}, Epochs: {args_cli.epochs}, Seed: {args_cli.seed}")

    args = build_args(args_cli.device, args_cli.epochs, args_cli.seed)
    os.chdir(PROJECT_ROOT)

    print("\n[1/4] Training model for visualization...")
    model, data, df = train_model(args)

    # Extract lambda_physics (learned balance)
    lam = float(torch.clamp(model.conc_ode.lambda_physics.detach().cpu(), 0.0, 1.0).item())
    print(f"  Learned λ_physics = {lam:.3f}")

    print("\n[2/4] Extracting ke / Vd per drug...")
    device = torch.device(args_cli.device)
    params_df = extract_pk_params(model, data, df, device)
    print(params_df.to_string(index=False))
    params_df.to_csv(out_dir / "pk_params_per_drug.csv", index=False)

    print("\n[3/4] Plotting ke/Vd figures...")
    plot_ke_vd(params_df, out_dir, lam)
    plot_ke_vs_known_halflife(params_df, out_dir)

    print("\n[4/4] Plotting concentration-time curves...")
    pred_df = get_predictions_with_time(model, data, df, device)
    plot_concentration_curves(pred_df, out_dir)

    print(f"\nDone. Figures saved to {out_dir.relative_to(PROJECT_ROOT)}/")


if __name__ == "__main__":
    main()
