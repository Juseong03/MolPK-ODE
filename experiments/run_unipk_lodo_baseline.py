"""
LODO PK prediction with a UniPK-like compartment Neural ODE baseline.

This baseline keeps the evaluation protocol of run_lodo_benchmark.py but replaces the
latent-state MolConcODE with a compartment-aware concentration solver:

  molecular/context encoder -> PK parameters -> continuous-time concentration

The implementation is intentionally lightweight and uses an Euler solver so it
can run inside the current codebase without torchdiffeq.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from experiments.train_molpkode import (
    add_dose_history_features,
    infer_dose_value,
    validate_smiles,
)
from experiments.run_lodo_benchmark import (
    DATA_PATH,
    OUT_DIR,
    MOL_REPR_CHOICES,
    MolecularGraphEncoder,
    build_encoder,
    build_graph_tensors,
    get_rdkit_desc_dim,
    load_chemberta_embeddings,
    lodo_split,
    metrics,
    select_features,
    set_seed,
    smiles_to_morgan,
    smiles_to_rdkit_desc,
)


RESULTS_DIR = PROJECT_ROOT / "results" / "pk_lodo_unipk_like"


@dataclass
class UniPKLikeData:
    x_train: torch.Tensor
    y_train: torch.Tensor
    g_train: torch.Tensor
    t_train: torch.Tensor
    dose_train: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor
    g_val: torch.Tensor
    t_val: torch.Tensor
    dose_val: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor
    g_test: torch.Tensor
    t_test: torch.Tensor
    dose_test: torch.Tensor
    meta_test: pd.DataFrame
    scaler_x: StandardScaler
    global_mean: float
    global_std: float
    features: list[str]


class UniPKLikeModel(nn.Module):
    def __init__(self, in_dim: int, graph_tensors: list, args, chemberta_embeddings: torch.Tensor | None = None):
        super().__init__()
        self.mol_repr = args.mol_repr
        self.graph_tensors = graph_tensors
        self.num_compartments = args.num_compartments
        self.ode_steps = args.n_ode_steps
        self.max_step_hours = args.max_step_hours
        self.target = args.target
        self.target_mean = float(args.target_mean)
        self.target_std = float(args.target_std)
        self.eps = 1e-8

        if self.mol_repr in ("graph_gat", "graph_gcn"):
            kind = "gat" if self.mol_repr == "graph_gat" else "gcn"
            self.graph_encoder = MolecularGraphEncoder(kind, args.graph_dim, args.graph_hidden, args.graph_heads)
            self.no_mol_emb = nn.Parameter(torch.zeros(args.graph_dim))
            nn.init.normal_(self.no_mol_emb, 0.0, 0.02)
            mol_dim = args.graph_dim
        elif self.mol_repr == "no_mol":
            self.graph_encoder = None
            self.no_mol_emb = nn.Parameter(torch.zeros(args.graph_dim))
            nn.init.normal_(self.no_mol_emb, 0.0, 0.02)
            mol_dim = args.graph_dim
        elif self.mol_repr == "chemberta":
            assert chemberta_embeddings is not None, "chemberta_embeddings required for mol_repr=chemberta"
            self.register_buffer("chemberta_cache", chemberta_embeddings)
            self.chemberta_proj = nn.Linear(chemberta_embeddings.shape[1], args.graph_dim, bias=False)
            self.no_mol_emb = nn.Parameter(torch.zeros(args.graph_dim))
            nn.init.normal_(self.no_mol_emb, 0.0, 0.02)
            self.graph_encoder = None
            mol_dim = args.graph_dim
        else:
            self.graph_encoder = None
            self.no_mol_emb = None
            mol_dim = 0

        self.tab_encoder = build_encoder(args.encoder, in_dim, args)
        fusion_dim = self.tab_encoder.out_dim + mol_dim + (1 if mol_dim > 0 else 0)
        self.param_net = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Linear(fusion_dim, args.hidden),
            nn.ReLU(),
            nn.Dropout(args.dropout),
            nn.Linear(args.hidden, args.hidden),
            nn.ReLU(),
            nn.Dropout(args.dropout),
            nn.Linear(args.hidden, self._n_params()),
        )
        self._mol_dim = mol_dim

    def _n_params(self) -> int:
        if self.num_compartments < 1:
            raise ValueError("num_compartments must be >= 1")
        return 2 + 2 * max(0, self.num_compartments - 1)

    def _get_mol_emb(self, graph_id: torch.Tensor, device: torch.device):
        if self.mol_repr == "no_mol":
            mol = self.no_mol_emb.unsqueeze(0).expand(len(graph_id), -1).to(device)
            has_mol = torch.zeros(len(graph_id), 1, device=device)
            return mol, has_mol
        if self.mol_repr in ("graph_gat", "graph_gcn"):
            cache = {}
            for gid in graph_id.detach().cpu().unique().tolist():
                gid = int(gid)
                if gid == 0:
                    cache[gid] = self.no_mol_emb.to(device)
                else:
                    nodes, adj = self.graph_tensors[gid - 1]
                    cache[gid] = self.graph_encoder.forward_one(nodes, adj, device)
            mol = torch.stack([cache[int(g)] for g in graph_id.detach().cpu().tolist()])
            has_mol = (graph_id > 0).float().view(-1, 1).to(device)
            return mol, has_mol
        if self.mol_repr == "chemberta":
            has_mol_mask = (graph_id > 0).to(device)
            idx = (graph_id - 1).clamp(min=0)
            raw = self.chemberta_cache[idx]
            proj = self.chemberta_proj(raw)
            if (~has_mol_mask).any():
                proj = proj.clone()
                proj[~has_mol_mask] = self.no_mol_emb.to(device)
            has_mol = has_mol_mask.float().view(-1, 1)
            return proj, has_mol
        return None, None

    def _solve_iv(self, params: torch.Tensor, dose: torch.Tensor, time_hours: torch.Tensor) -> torch.Tensor:
        batch = params.size(0)
        device = params.device
        conc = torch.zeros(batch, self.num_compartments, device=device, dtype=params.dtype)

        volume = params[:, 0].clamp_min(self.eps)
        clearance = params[:, 1].clamp_min(self.eps)
        central0 = dose.clamp_min(self.eps) / volume
        conc[:, 0] = central0

        if self.num_compartments > 1:
            rates = params[:, 2:].view(batch, self.num_compartments - 1, 2).clamp_min(self.eps)
        else:
            rates = None

        time_hours = time_hours.clamp_min(0.0)
        n_steps = max(1, self.ode_steps)
        max_time = float(time_hours.max().detach().cpu().item()) if len(time_hours) else 0.0
        if max_time > 0:
            n_steps = max(n_steps, int(np.ceil(max_time / max(self.max_step_hours, 1e-4))))
        dt = time_hours / n_steps
        for _ in range(n_steps):
            dconc = torch.zeros_like(conc)
            central = conc[:, 0]
            dcentral = -(clearance / volume) * central
            if self.num_compartments > 1:
                for idx in range(self.num_compartments - 1):
                    kout = rates[:, idx, 0]
                    kin = rates[:, idx, 1]
                    peripheral = conc[:, idx + 1]
                    dcentral = dcentral - kout * central + kin * peripheral
                    dconc[:, idx + 1] = kout * central - kin * peripheral
            dconc[:, 0] = dcentral
            conc = (conc + dt.unsqueeze(1) * dconc).clamp_min(0.0)
        return conc[:, 0]

    def forward(self, x: torch.Tensor, graph_id: torch.Tensor, time_hours: torch.Tensor, dose: torch.Tensor) -> torch.Tensor:
        tab = self.tab_encoder(x)
        if self._mol_dim > 0:
            mol, has_mol = self._get_mol_emb(graph_id, x.device)
            fused = torch.cat([tab, mol, has_mol], dim=1)
        else:
            fused = tab
        params = self._bounded_params(self.param_net(fused))
        concentration = self._solve_iv(params, dose, time_hours)
        pred_space = concentration.clamp_min(self.eps)
        if self.target == "target_log_dv":
            pred_space = torch.log(pred_space)
        return (pred_space - self.target_mean) / self.target_std

    def _bounded_params(self, raw: torch.Tensor) -> torch.Tensor:
        volume = 0.05 + 20.0 * torch.sigmoid(raw[:, :1])
        clearance = 0.01 + 5.0 * torch.sigmoid(raw[:, 1:2])
        if raw.size(1) > 2:
            rates = 0.001 + 1.0 * torch.sigmoid(raw[:, 2:])
            return torch.cat([volume, clearance, rates], dim=1)
        return torch.cat([volume, clearance], dim=1)


def prepare_unipk_like(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target: str,
    args,
    smiles_to_id: dict[str, int],
    morgan_fps: dict[str, np.ndarray] | None = None,
    rdkit_descs: dict[str, np.ndarray] | None = None,
) -> UniPKLikeData:
    def add_mol_cols(df: pd.DataFrame, feat_dict: dict[str, np.ndarray], prefix: str, n_feats: int) -> pd.DataFrame:
        drug_col = df["dataset"].astype(str)
        mat = np.vstack([feat_dict.get(d, np.zeros(n_feats, dtype="float32")) for d in drug_col])
        fdf = pd.DataFrame(mat, columns=[f"{prefix}_{i}" for i in range(n_feats)], index=df.index)
        return pd.concat([df, fdf], axis=1)

    if morgan_fps is not None:
        train_df = add_mol_cols(train_df, morgan_fps, "morgan", args.morgan_bits)
        val_df = add_mol_cols(val_df, morgan_fps, "morgan", args.morgan_bits)
        test_df = add_mol_cols(test_df, morgan_fps, "morgan", args.morgan_bits)

    if rdkit_descs is not None:
        n_desc = get_rdkit_desc_dim()
        train_df = add_mol_cols(train_df, rdkit_descs, "rdkdesc", n_desc)
        val_df = add_mol_cols(val_df, rdkit_descs, "rdkdesc", n_desc)
        test_df = add_mol_cols(test_df, rdkit_descs, "rdkdesc", n_desc)

    features = select_features(train_df)
    if not features:
        raise ValueError("No numeric features found.")

    def graph_ids(df: pd.DataFrame) -> np.ndarray:
        return df["dataset"].astype(str).map(lambda d: smiles_to_id.get(d, 0)).to_numpy(dtype="int64")

    train_targets = train_df[target].dropna()
    g_mean = float(train_targets.mean())
    g_std = float(train_targets.std(ddof=0))
    if not np.isfinite(g_std) or g_std < 1e-8:
        g_std = 1.0

    def scale_y(df: pd.DataFrame) -> np.ndarray:
        vals = df[target].to_numpy(dtype="float32")
        return ((vals - g_mean) / g_std).astype("float32")

    def raw_time(df: pd.DataFrame) -> np.ndarray:
        return df["time"].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype="float32")

    def raw_dose(df: pd.DataFrame) -> np.ndarray:
        dose = infer_dose_value(df).to_numpy(dtype="float32")
        return np.clip(dose, 1e-8, None)

    sx = StandardScaler()
    x_tr = train_df[features].replace([np.inf, -np.inf], np.nan).fillna(0.0).astype("float32").to_numpy()
    x_va = val_df[features].replace([np.inf, -np.inf], np.nan).fillna(0.0).astype("float32").to_numpy()
    x_te = test_df[features].replace([np.inf, -np.inf], np.nan).fillna(0.0).astype("float32").to_numpy()

    meta_cols = [c for c in ("dataset", "drug", "global_subject_id", "split_group", "time", target) if c in test_df.columns]
    return UniPKLikeData(
        x_train=torch.tensor(sx.fit_transform(x_tr), dtype=torch.float32),
        y_train=torch.tensor(scale_y(train_df), dtype=torch.float32),
        g_train=torch.tensor(graph_ids(train_df), dtype=torch.long),
        t_train=torch.tensor(raw_time(train_df), dtype=torch.float32),
        dose_train=torch.tensor(raw_dose(train_df), dtype=torch.float32),
        x_val=torch.tensor(sx.transform(x_va), dtype=torch.float32),
        y_val=torch.tensor(scale_y(val_df), dtype=torch.float32),
        g_val=torch.tensor(graph_ids(val_df), dtype=torch.long),
        t_val=torch.tensor(raw_time(val_df), dtype=torch.float32),
        dose_val=torch.tensor(raw_dose(val_df), dtype=torch.float32),
        x_test=torch.tensor(sx.transform(x_te), dtype=torch.float32),
        y_test=torch.tensor(scale_y(test_df), dtype=torch.float32),
        g_test=torch.tensor(graph_ids(test_df), dtype=torch.long),
        t_test=torch.tensor(raw_time(test_df), dtype=torch.float32),
        dose_test=torch.tensor(raw_dose(test_df), dtype=torch.float32),
        meta_test=test_df[meta_cols].reset_index(drop=True),
        scaler_x=sx,
        global_mean=g_mean,
        global_std=g_std,
        features=features,
    )


def train_unipk_like(data: UniPKLikeData, graph_tensors: list, args, chemberta_embeddings: torch.Tensor | None = None) -> UniPKLikeModel:
    device = torch.device(args.device)
    args.target_mean = data.global_mean
    args.target_std = data.global_std
    model = UniPKLikeModel(len(data.features), graph_tensors, args, chemberta_embeddings=chemberta_embeddings).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loader = DataLoader(
        TensorDataset(data.x_train, data.y_train, data.g_train, data.t_train, data.dose_train),
        batch_size=min(args.batch_size, len(data.x_train)),
        shuffle=True,
    )
    best_val = float("inf")
    best_state = None
    patience_left = args.patience

    for _ in range(args.epochs):
        model.train()
        for xb, yb, gb, tb, db in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            gb = gb.to(device)
            tb = tb.to(device)
            db = db.to(device)
            opt.zero_grad()
            pred = model(xb, gb, tb, db)
            F.mse_loss(pred, yb).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            pred_val = model(
                data.x_val.to(device),
                data.g_val.to(device),
                data.t_val.to(device),
                data.dose_val.to(device),
            ).cpu().numpy()
        val_rmse = float(np.sqrt(np.mean((pred_val - data.y_val.numpy()) ** 2)))
        if val_rmse < best_val - 1e-8:
            best_val = val_rmse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_left = args.patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    if best_state:
        model.load_state_dict(best_state)
    return model


def evaluate_unipk_like(model: UniPKLikeModel, data: UniPKLikeData, args) -> tuple[np.ndarray, np.ndarray]:
    device = torch.device(args.device)
    model.eval()
    with torch.no_grad():
        pred_scaled = model(
            data.x_test.to(device),
            data.g_test.to(device),
            data.t_test.to(device),
            data.dose_test.to(device),
        ).cpu().numpy()
    true_scaled = data.y_test.numpy()
    pred = pred_scaled * data.global_std + data.global_mean
    true = true_scaled * data.global_std + data.global_mean
    return true, pred


def run(args) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(args.data_path, low_memory=False)
    df["task_label"] = df["target_type"].astype(str).str.lower().apply(
        lambda x: "pk" if x.startswith("pk") else ("pd" if x.startswith("pd") else None)
    )
    df = df[df["task_label"] == "pk"].copy()

    has_smiles = df["smiles_for_model"].notna() & df["smiles_for_model"].astype(str).str.strip().ne("")
    df = df[has_smiles].copy()
    unique_smiles_map: dict[str, str] = {}
    for _, row in df[["dataset", "smiles_for_model"]].drop_duplicates("dataset").iterrows():
        try:
            unique_smiles_map[row["dataset"]] = validate_smiles(str(row["smiles_for_model"]))
        except ValueError:
            pass
    df = df[df["dataset"].isin(unique_smiles_map)].copy()

    drugs = sorted(unique_smiles_map.keys())
    if args.test_drugs:
        wanted = set(args.test_drugs)
        drugs = [drug for drug in drugs if drug in wanted]
        if not drugs:
            raise ValueError(f"No matching test drugs found in {sorted(wanted)}")

    all_smiles = [unique_smiles_map[d] for d in sorted(unique_smiles_map)]
    graph_tensors = build_graph_tensors(all_smiles)
    smiles_to_id = {d: i + 1 for i, d in enumerate(sorted(unique_smiles_map))}
    df["graph_id"] = df["dataset"].map(smiles_to_id).fillna(0).astype(int)

    morgan_fps = {d: smiles_to_morgan(unique_smiles_map[d], args.morgan_bits) for d in drugs} if args.mol_repr == "morgan_fp" else None
    rdkit_descs = None
    if args.mol_repr == "rdkit_desc":
        rdkit_descs = {d: smiles_to_rdkit_desc(unique_smiles_map[d]) for d in drugs}
    chemberta_embeddings = None
    if args.mol_repr == "chemberta":
        chemberta_embeddings = load_chemberta_embeddings(all_smiles, args.chemberta_model, args.device)

    if args.include_dose_history:
        df = add_dose_history_features(df, args.dose_windows)

    df = df[df[args.target].notna()].copy()

    rows = []
    pred_rows = []
    for test_drug in drugs:
        train_df, val_df, test_df = lodo_split(df, test_drug, args.val_size, args.seed)
        data = prepare_unipk_like(
            train_df,
            val_df,
            test_df,
            args.target,
            args,
            smiles_to_id,
            morgan_fps=morgan_fps,
            rdkit_descs=rdkit_descs,
        )
        model = train_unipk_like(data, graph_tensors, args, chemberta_embeddings=chemberta_embeddings)
        true, pred = evaluate_unipk_like(model, data, args)
        m = metrics(true, pred)
        rows.append({
            "test_drug": test_drug,
            "model_family": "unipk_like",
            "mol_repr": args.mol_repr,
            "encoder": args.encoder,
            "num_compartments": args.num_compartments,
            "seed": args.seed,
            "n_train": len(train_df),
            "n_val": len(val_df),
            "n_test": len(test_df),
            "n_features": len(data.features),
            **{f"test_{k}": v for k, v in m.items()},
        })
        for i, (_, meta_row) in enumerate(data.meta_test.iterrows()):
            pred_rows.append({
                "test_drug": test_drug,
                "model_family": "unipk_like",
                "mol_repr": args.mol_repr,
                "seed": args.seed,
                "dataset": meta_row.get("dataset"),
                "global_subject_id": meta_row.get("global_subject_id"),
                "time": meta_row.get("time"),
                "y_true": float(true[i]),
                "y_pred": float(pred[i]),
                "residual": float(pred[i] - true[i]),
                "abs_error": float(abs(pred[i] - true[i])),
            })
    return pd.DataFrame(rows), pd.DataFrame(pred_rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LODO PK prediction with UniPK-like compartment ODE baseline")
    parser.add_argument("--data-path", default=str(DATA_PATH))
    parser.add_argument("--mol-repr", default="graph_gat", choices=MOL_REPR_CHOICES)
    parser.add_argument("--encoder", default="resmlp", choices=["mlp", "resmlp"])
    parser.add_argument("--target", default="target_log_dv", choices=["target_dv", "target_log_dv"])
    parser.add_argument("--include-dose-history", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dose-windows", nargs="*", type=float, default=[24.0, 48.0, 72.0, 168.0])
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--graph-dim", type=int, default=32)
    parser.add_argument("--graph-hidden", type=int, default=16)
    parser.add_argument("--graph-heads", type=int, default=2)
    parser.add_argument("--num-compartments", type=int, default=3)
    parser.add_argument("--n-ode-steps", type=int, default=40)
    parser.add_argument("--max-step-hours", type=float, default=0.25)
    parser.add_argument("--morgan-bits", type=int, default=1024)
    parser.add_argument("--chemberta-model", default="seyonec/ChemBERTa-zinc-base-v1")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", default=str(RESULTS_DIR))
    parser.add_argument("--test-drugs", nargs="*", default=None, help="Optional subset of held-out drugs to evaluate")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results, predictions = run(args)
    results = results.sort_values(["mol_repr", "test_drug"]).reset_index(drop=True)
    tag = f"unipk_like_{args.mol_repr}_{args.encoder}_c{args.num_compartments}_seed{args.seed}"
    results.to_csv(out_dir / f"lodo_results_{tag}.csv", index=False)
    predictions.to_csv(out_dir / f"lodo_predictions_{tag}.csv", index=False)
    with open(out_dir / f"lodo_run_config_{tag}.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    print(f"\n[lodo_unipk_like] Results summary (mol_repr={args.mol_repr}):")
    print(results[["test_drug", "test_rmse", "test_mae", "test_r2"]].to_string(index=False))
    print(f"[lodo_unipk_like] Macro RMSE: {results['test_rmse'].mean():.4f}")
    print(f"[lodo_unipk_like] Saved to {out_dir}")


if __name__ == "__main__":
    main()
