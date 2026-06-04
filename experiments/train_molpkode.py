from __future__ import annotations

import argparse
import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from rdkit import Chem


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from models.graph_layers import SimpleGAT, SimpleGCN
from models.ode_utils import ConcentrationODE, GraphConditionedLatentDynamics
from utils.graph_utils import smiles_to_graph

DATA_PATH = PROJECT_ROOT / "data" / "model_datasets" / "pooled" / "pkpd_pooled_with_mol_optional.csv"
OUT_DIR = PROJECT_ROOT / "results" / "molpkode"

ID_COLS = {
    "observation_id", "dataset", "drug", "source_path", "row_in_source",
    "subject_id", "global_subject_id", "target_source_column", "time_unit",
    "target_type", "study", "analyte", "split_group", "split_recommendation",
}
TARGET_COLS = {"target_dv", "target_log_dv", "has_target", "target_scaled"}
MOLECULE_COLS = {
    "smiles_for_model", "smiles_resolution_source", "pubchem_cid", "pubchem_url",
    "pubchem_inchikey", "molecular_formula", "molecular_weight",
    "is_molecule_model_eligible", "molecule_exclusion_reason",
    "has_smiles", "has_pubchem_evidence",
}
TASK_TO_ID = {"pk": 0, "pd": 1}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def normalize_task(value: str) -> str | None:
    text = str(value).lower()
    # "PK_log_transformed" is a bacterial-killing PD assay (CFU/mL), not drug concentration.
    # Exclude it so the PK model only sees true drug concentration endpoints.
    if text == "pk_log_transformed":
        return None
    if text.startswith("pk"):
        return "pk"
    if text.startswith("pd"):
        return "pd"
    return None


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = y_true.reshape(-1)
    y_pred = y_pred.reshape(-1)
    diff = y_pred - y_true
    mse = float(np.mean(diff**2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(diff)))
    denom = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - float(np.sum(diff**2)) / (denom + 1e-12)
    return {"mse": mse, "rmse": rmse, "mae": mae, "r2": r2}


def split_groups(df: pd.DataFrame, seed: int, test_size: float, val_size: float):
    groups = df["split_group"].fillna(df["global_subject_id"]).astype(str)
    if "dataset" not in df.columns:
        idx = np.arange(len(df))
        gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        train_val_idx, test_idx = next(gss_test.split(idx, groups=groups))
        train_val_groups = groups.iloc[train_val_idx]
        relative_val_size = val_size / max(1e-8, 1.0 - test_size)
        gss_val = GroupShuffleSplit(n_splits=1, test_size=relative_val_size, random_state=seed + 1)
        train_sub, val_sub = next(gss_val.split(train_val_idx, groups=train_val_groups))
        return train_val_idx[train_sub], train_val_idx[val_sub], test_idx

    group_frame = (
        pd.DataFrame({"group": groups, "dataset": df["dataset"].astype(str), "idx": np.arange(len(df))})
        .groupby("group", sort=False)
        .agg(dataset=("dataset", "first"), idx=("idx", list))
        .reset_index()
    )
    rng = np.random.default_rng(seed)
    train_idx, val_idx, test_idx = [], [], []
    for _, part in group_frame.groupby("dataset", sort=True):
        order = part.index.to_numpy()
        rng.shuffle(order)
        n_groups = len(order)
        if n_groups < 3:
            train_cut = max(1, n_groups - 1)
            train_groups, val_groups, test_groups = order[:train_cut], order[train_cut:], []
        else:
            n_test = int(round(n_groups * test_size))
            n_test = min(max(1, n_test), n_groups - 2)
            n_val = int(round(n_groups * val_size))
            n_val = min(max(1, n_val), n_groups - n_test - 1)
            test_groups = order[:n_test]
            val_groups = order[n_test:n_test + n_val]
            train_groups = order[n_test + n_val:]

        for group_indices in group_frame.loc[train_groups, "idx"]:
            train_idx.extend(group_indices)
        for group_indices in group_frame.loc[val_groups, "idx"]:
            val_idx.extend(group_indices)
        for group_indices in group_frame.loc[test_groups, "idx"]:
            test_idx.extend(group_indices)

    return np.array(train_idx), np.array(val_idx), np.array(test_idx)


def subsample_train_groups(
    df: pd.DataFrame,
    train_idx: np.ndarray,
    fraction: float,
    seed: int,
    group_col: str = "split_group",
) -> np.ndarray:
    if fraction >= 0.999 or len(train_idx) == 0:
        return train_idx
    if fraction <= 0:
        raise ValueError("train_fraction must be positive")
    train_df = df.iloc[train_idx].copy()
    if group_col not in train_df.columns:
        rng = np.random.default_rng(seed)
        n_keep = max(1, int(round(len(train_idx) * fraction)))
        keep = np.sort(rng.choice(train_idx, size=n_keep, replace=False))
        return keep
    groups = train_df[group_col].fillna(train_df.get("global_subject_id", train_df.index)).astype(str)
    unique_groups = np.array(sorted(groups.unique()))
    rng = np.random.default_rng(seed)
    n_keep_groups = max(1, int(round(len(unique_groups) * fraction)))
    chosen = rng.choice(unique_groups, size=n_keep_groups, replace=False)
    mask = groups.isin(chosen).to_numpy()
    keep = train_idx[mask]
    if len(keep) == 0:
        keep = np.array([int(train_idx[0])])
    return np.array(sorted(keep))


def add_indicator_features(df: pd.DataFrame, include_dataset: bool, include_drug: bool) -> pd.DataFrame:
    out = df.copy()
    pieces = [out]
    if include_dataset:
        pieces.append(pd.get_dummies(out["dataset"].astype(str), prefix="dataset", dtype=float))
    if include_drug:
        pieces.append(pd.get_dummies(out["drug"].astype(str), prefix="drug", dtype=float))
    return pd.concat(pieces, axis=1)


def infer_dose_value(df: pd.DataFrame) -> pd.Series:
    candidates = []
    for col in ("dose", "amt", "raw_AMT", "AMT", "DOSE"):
        if col in df.columns:
            candidates.append(pd.to_numeric(df[col], errors="coerce"))
    if not candidates:
        return pd.Series(np.zeros(len(df), dtype="float64"), index=df.index)
    dose = candidates[0].copy()
    for candidate in candidates[1:]:
        dose = dose.fillna(candidate)
    dose = dose.fillna(0.0).clip(lower=0.0)
    return dose


def add_dose_history_features(df: pd.DataFrame, windows: list[float]) -> pd.DataFrame:
    out = df.copy()
    out["dose_event_amount"] = infer_dose_value(out).astype("float64")
    out["dose_event_indicator"] = (out["dose_event_amount"] > 0).astype("float64")
    out["time_for_history"] = pd.to_numeric(out.get("time", 0.0), errors="coerce").fillna(0.0).astype("float64")
    group_col = "split_group" if "split_group" in out.columns else "global_subject_id"
    if group_col not in out.columns:
        group_col = "dataset"

    for window in windows:
        label = str(int(window)) if float(window).is_integer() else str(window).replace(".", "p")
        out[f"dose_sum_{label}h"] = 0.0
        out[f"dose_count_{label}h"] = 0.0

    out["dose_total_prior"] = 0.0
    out["dose_count_prior"] = 0.0
    out["time_since_last_dose"] = 0.0

    for _, idx in out.groupby(group_col, sort=False).groups.items():
        part = out.loc[idx].sort_values(["time_for_history", "observation_id"] if "observation_id" in out.columns else ["time_for_history"])
        times = part["time_for_history"].to_numpy(dtype="float64")
        doses = part["dose_event_amount"].to_numpy(dtype="float64")
        is_dose = doses > 0
        csum = np.cumsum(doses)
        ccount = np.cumsum(is_dose.astype("float64"))

        total_prior = csum - doses
        count_prior = ccount - is_dose.astype("float64")
        last_dose_time = np.full(len(part), np.nan, dtype="float64")
        last_seen = np.nan
        for i, (time, flag) in enumerate(zip(times, is_dose)):
            last_dose_time[i] = last_seen
            if flag:
                last_seen = time
        since_last = np.where(np.isfinite(last_dose_time), times - last_dose_time, 0.0)

        out.loc[part.index, "dose_total_prior"] = total_prior
        out.loc[part.index, "dose_count_prior"] = count_prior
        out.loc[part.index, "time_since_last_dose"] = np.clip(since_last, 0.0, None)

        # Amount of the most recent prior dose event (0 before first dose)
        last_dose_amts = np.zeros(len(part), dtype="float64")
        last_amt = 0.0
        for i, (amt, flag) in enumerate(zip(doses, is_dose)):
            last_dose_amts[i] = last_amt
            if flag:
                last_amt = amt
        out.loc[part.index, "last_dose_amount"] = last_dose_amts

        for window in windows:
            label = str(int(window)) if float(window).is_integer() else str(window).replace(".", "p")
            sums = np.zeros(len(part), dtype="float64")
            counts = np.zeros(len(part), dtype="float64")
            left = 0
            rolling_sum = 0.0
            rolling_count = 0.0
            for right, time in enumerate(times):
                while left < right and times[left] < time - window:
                    rolling_sum -= doses[left]
                    rolling_count -= float(is_dose[left])
                    left += 1
                sums[right] = rolling_sum
                counts[right] = rolling_count
                rolling_sum += doses[right]
                rolling_count += float(is_dose[right])
            out.loc[part.index, f"dose_sum_{label}h"] = sums
            out.loc[part.index, f"dose_count_{label}h"] = counts

    out["log1p_dose_event_amount"] = np.log1p(out["dose_event_amount"].clip(lower=0.0))
    out["log1p_dose_total_prior"] = np.log1p(out["dose_total_prior"].clip(lower=0.0))
    out["log1p_last_dose_amount"] = np.log1p(out["last_dose_amount"].clip(lower=0.0))
    for col in [c for c in out.columns if c.startswith("dose_sum_")]:
        out[f"log1p_{col}"] = np.log1p(out[col].clip(lower=0.0))
    return out


def validate_smiles(smiles: str) -> str:
    smiles = str(smiles)
    if not smiles or smiles.lower() == "nan":
        raise ValueError("Missing SMILES value")
    if Chem.MolFromSmiles(smiles) is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    return smiles


def select_features(df: pd.DataFrame) -> list[str]:
    blocked = ID_COLS | TARGET_COLS | MOLECULE_COLS | {"task_label", "task_id", "scale_group", "graph_id", "time"}
    features = []
    for col in df.columns:
        if col in blocked:
            continue
        if pd.api.types.is_numeric_dtype(df[col]) and df[col].notna().sum() > 0:
            if df[col].nunique(dropna=True) > 1:
                features.append(col)
    return features


class MLPEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden: int, depth: int, dropout: float):
        super().__init__()
        layers = []
        d = in_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout)]
            d = hidden
        self.net = nn.Sequential(*layers)
        self.out_dim = hidden

    def forward(self, x):
        return self.net(x)


class ResBlock(nn.Module):
    def __init__(self, hidden: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden, hidden),
        )

    def forward(self, x):
        return x + self.net(x)


class ResMLPEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden: int, depth: int, dropout: float):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU())
        self.blocks = nn.Sequential(*[ResBlock(hidden, dropout) for _ in range(depth)])
        self.norm = nn.LayerNorm(hidden)
        self.out_dim = hidden

    def forward(self, x):
        return self.norm(self.blocks(self.stem(x)))


class CNNEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden: int, depth: int, dropout: float):
        super().__init__()
        layers = [nn.Conv1d(1, hidden, kernel_size=3, padding=1), nn.ReLU()]
        for _ in range(max(0, depth - 1)):
            layers += [nn.Conv1d(hidden, hidden, kernel_size=3, padding=1), nn.ReLU(), nn.Dropout(dropout)]
        self.conv = nn.Sequential(*layers)
        self.out_dim = hidden

    def forward(self, x):
        return self.conv(x.unsqueeze(1)).mean(dim=-1)


class RNNEncoder(nn.Module):
    def __init__(self, kind: str, in_dim: int, hidden: int, depth: int, dropout: float):
        super().__init__()
        cls = nn.LSTM if kind == "lstm" else nn.GRU
        self.input_proj = nn.Linear(1, hidden)
        self.rnn = cls(hidden, hidden, num_layers=depth, batch_first=True, dropout=dropout if depth > 1 else 0.0)
        self.out_dim = hidden

    def forward(self, x):
        z = self.input_proj(x.unsqueeze(-1))
        out, _ = self.rnn(z)
        return out[:, -1]


class TransformerEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden: int, depth: int, dropout: float, n_heads: int):
        super().__init__()
        if hidden % n_heads != 0:
            n_heads = 1
        self.weight = nn.Parameter(torch.empty(in_dim, hidden))
        self.bias = nn.Parameter(torch.zeros(in_dim, hidden))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.cls = nn.Parameter(torch.zeros(1, 1, hidden))
        layer = nn.TransformerEncoderLayer(hidden, n_heads, hidden * 2, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, depth)
        self.out_dim = hidden

    def forward(self, x):
        tokens = x.unsqueeze(-1) * self.weight + self.bias
        cls = self.cls.expand(x.size(0), -1, -1)
        return self.encoder(torch.cat([cls, tokens], dim=1))[:, 0]


class MoEEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden: int, depth: int, dropout: float, num_experts: int):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU())
        self.experts = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden))
            for _ in range(num_experts)
        ])
        self.gate = nn.Linear(hidden, num_experts)
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(depth)])
        self.out_dim = hidden

    def forward(self, x):
        z = self.in_proj(x)
        weights = F.softmax(self.gate(z), dim=-1)
        stacked = torch.stack([expert(z) for expert in self.experts], dim=1)
        z = z + (stacked * weights.unsqueeze(-1)).sum(dim=1)
        for norm in self.norms:
            z = norm(z)
        return z


def build_encoder(name: str, in_dim: int, args):
    if name == "mlp":
        return MLPEncoder(in_dim, args.hidden, args.depth, args.dropout)
    if name == "resmlp":
        return ResMLPEncoder(in_dim, args.hidden, args.depth, args.dropout)
    if name == "cnn":
        return CNNEncoder(in_dim, args.hidden, args.depth, args.dropout)
    if name == "lstm":
        return RNNEncoder("lstm", in_dim, args.hidden, args.depth, args.dropout)
    if name == "gru":
        return RNNEncoder("gru", in_dim, args.hidden, args.depth, args.dropout)
    if name == "transformer":
        return TransformerEncoder(in_dim, args.hidden, args.depth, args.dropout, args.n_heads)
    if name == "moe":
        return MoEEncoder(in_dim, args.hidden, args.depth, args.dropout, args.num_experts)
    raise ValueError(f"Unsupported encoder: {name}")


class MolecularGraphEncoder(nn.Module):
    def __init__(self, graph_kind: str, graph_dim: int, args):
        super().__init__()
        self.graph_dim = graph_dim
        if graph_kind == "gcn":
            self.net = SimpleGCN(nfeat=10, nhid=args.graph_hidden, nclass=graph_dim, dropout=args.dropout)
        elif graph_kind == "gat":
            self.net = SimpleGAT(
                nfeat=10,
                nhid=args.graph_hidden,
                nclass=graph_dim,
                dropout=args.dropout,
                nheads=args.graph_heads,
            )
        else:
            raise ValueError(f"Unsupported graph encoder: {graph_kind}")

    def forward_one(self, nodes: torch.Tensor, adj: torch.Tensor, device: torch.device) -> torch.Tensor:
        node_emb = self.net(nodes.to(device), adj.to(device))
        return node_emb.mean(dim=0)


class GraphFusionBase(nn.Module):
    def __init__(
        self,
        encoder_name: str,
        in_dim: int,
        feature_names: list[str],
        graph_tensors: list[tuple[torch.Tensor, torch.Tensor]],
        args,
    ):
        super().__init__()
        self.tabular_encoder = build_encoder(encoder_name, in_dim, args)
        self.feature_names = feature_names
        self.graph_tensors = graph_tensors
        self.graph_encoder_name = args.graph_encoder
        self.molecular_mode = args.molecular_mode
        self.dynamics_mode = args.dynamics_mode
        # FiLM also conditions h on mol_emb; ConcentrationODE already does that via ke/Vd.
        # Double molecular conditioning creates interference → disable FiLM for physics mode.
        effective_film = args.use_film and (args.dynamics_mode != "physics")
        self.use_film = effective_film
        self.graph_encoder = MolecularGraphEncoder(args.graph_encoder, args.graph_dim, args)
        self.no_mol_embedding = nn.Parameter(torch.zeros(args.graph_dim))
        if args.no_mol_embedding == "learned":
            nn.init.normal_(self.no_mol_embedding, mean=0.0, std=0.02)
        else:
            self.no_mol_embedding.requires_grad_(False)
        self.cond_dim = args.graph_dim
        fusion_dim = self.tabular_encoder.out_dim + self.cond_dim + 1
        self.init_fusion = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Linear(fusion_dim, args.hidden),
            nn.ReLU(),
            nn.Dropout(args.dropout),
        )
        self.ode_steps = args.n_euler_steps

        # physics mode: ConcentrationODE handles dynamics; generic/none: latent ODE.
        latent_dynamics_mode = "none" if args.dynamics_mode == "physics" else args.dynamics_mode
        self.dynamics = GraphConditionedLatentDynamics(
            hidden=args.hidden,
            cond_dim=self.cond_dim,
            dropout=args.dropout,
            dynamics_mode=latent_dynamics_mode,
            physics_lambda_init=args.physics_lambda_init,
            use_film=effective_film,
        )


        if args.dynamics_mode == "physics":
            self.conc_ode = ConcentrationODE(
                mol_dim=self.cond_dim,
                hidden=max(16, args.hidden // 4),
                steps=args.n_euler_steps,
                physics_lambda_init=args.physics_lambda_init,
                dropout=args.dropout,
            )
            # Project concat(h, C_pred) back to hidden dim
            self.conc_fusion = nn.Sequential(
                nn.LayerNorm(args.hidden + 1),
                nn.Linear(args.hidden + 1, args.hidden),
                nn.ReLU(),
            )
            self.lambda_physics = self.conc_ode.lambda_physics
        else:
            self.conc_ode = None
            self.conc_fusion = None
            self.lambda_physics = self.dynamics.lambda_physics

        # Feature index for log1p_last_dose_amount (used by ConcentrationODE)
        self.last_dose_feat_idx = (
            feature_names.index("log1p_last_dose_amount")
            if "log1p_last_dose_amount" in feature_names
            else None
        )

        self.ode_norm = nn.LayerNorm(args.hidden)
        self.out_dim = args.hidden

    def graph_batch(self, graph_id: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        unique_ids = graph_id.detach().cpu().unique(sorted=True).tolist()
        cache = {}
        for gid in unique_ids:
            gid = int(gid)
            if gid == 0 or self.molecular_mode == "no_mol_only":
                cache[gid] = self.no_mol_embedding.to(device)
            else:
                nodes, adj = self.graph_tensors[gid - 1]
                cache[gid] = self.graph_encoder.forward_one(nodes, adj, device)
        graph = torch.stack([cache[int(gid)] for gid in graph_id.detach().cpu().tolist()], dim=0)
        has_mol = (graph_id > 0).float().view(-1, 1).to(device)
        if self.molecular_mode == "no_mol_only":
            has_mol = torch.zeros_like(has_mol)
        return graph, has_mol

    def encode(self, x: torch.Tensor, graph_id: torch.Tensor, tau: torch.Tensor, tau_dose: torch.Tensor) -> torch.Tensor:
        tab = self.tabular_encoder(x)
        graph, has_mol = self.graph_batch(graph_id, x.device)
        cond = graph
        h = self.init_fusion(torch.cat([tab, cond, has_mol], dim=1))
        h = self.dynamics.initialize_state(h, cond, has_mol)  # FiLM init always runs

        if self.dynamics_mode == "physics" and self.conc_ode is not None:
            # Concentration ODE: physics-informed, drug-specific ke/Vd from mol_emb
            dose_std = (
                x[:, self.last_dose_feat_idx]
                if self.last_dose_feat_idx is not None
                else torch.zeros(x.size(0), device=x.device)
            )
            C_pred, _ = self.conc_ode(graph, dose_std, tau_dose)
            # Zero-mask rows with no prior dose context (tau_dose ≈ 0): physically
            # correct (no drug present) and ensures ablation "w/o dose history" is clean.
            has_prior_dose = (tau_dose > 1e-6).float()
            C_pred = C_pred * has_prior_dose
            h = self.conc_fusion(torch.cat([h, C_pred.unsqueeze(-1)], dim=-1))
        elif self.dynamics_mode == "generic":
            # Legacy latent-space ODE with generic neural vector field
            h = self.dynamics.evolve(h, cond, tau, self.ode_steps)
        # dynamics_mode == "none": h is already the initialised state, no evolution

        return self.ode_norm(h)


class RegressionModel(GraphFusionBase):
    def __init__(
        self,
        encoder_name: str,
        in_dim: int,
        feature_names: list[str],
        graph_tensors: list[tuple[torch.Tensor, torch.Tensor]],
        args,
    ):
        super().__init__(encoder_name, in_dim, feature_names, graph_tensors, args)
        self.head = nn.Linear(self.out_dim, 1)

    def forward(self, x, graph_id, tau, tau_dose=None):
        if tau_dose is None:
            tau_dose = torch.zeros(x.size(0), device=x.device)
        return self.head(self.encode(x, graph_id, tau, tau_dose)).squeeze(-1)


class MultiTaskModel(GraphFusionBase):
    def __init__(
        self,
        encoder_name: str,
        in_dim: int,
        feature_names: list[str],
        graph_tensors: list[tuple[torch.Tensor, torch.Tensor]],
        args,
    ):
        super().__init__(encoder_name, in_dim, feature_names, graph_tensors, args)
        self.heads = nn.ModuleDict({"pk": nn.Linear(self.out_dim, 1), "pd": nn.Linear(self.out_dim, 1)})

    def forward(self, x, graph_id, task_id, tau, tau_dose=None):
        if tau_dose is None:
            tau_dose = torch.zeros(x.size(0), device=x.device)
        z = self.encode(x, graph_id, tau, tau_dose)
        pred = torch.zeros(x.size(0), device=x.device)
        for task, tid in TASK_TO_ID.items():
            mask = task_id == tid
            if mask.any():
                pred[mask] = self.heads[task](z[mask]).squeeze(-1)
        return pred


@dataclass
class Prepared:
    x_train: torch.Tensor
    y_train: torch.Tensor
    t_train: torch.Tensor
    g_train: torch.Tensor
    tau_train: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor
    t_val: torch.Tensor
    g_val: torch.Tensor
    tau_val: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor
    t_test: torch.Tensor
    g_test: torch.Tensor
    tau_test: torch.Tensor
    meta_train: pd.DataFrame
    meta_val: pd.DataFrame
    meta_test: pd.DataFrame
    scaler_x: StandardScaler
    target_stats: dict[str, tuple[float, float]]
    global_target_stats: tuple[float, float]
    features: list[str]
    target_scaling: str
    mol_representation: str
    graph_tensors: list[tuple[torch.Tensor, torch.Tensor]]
    graph_encoder: str
    time_max: float
    tau_dose_train: torch.Tensor  # time_since_last_dose / time_max (normalised)
    tau_dose_val: torch.Tensor
    tau_dose_test: torch.Tensor


def scale_group(row: pd.Series, mode: str) -> str:
    if mode == "global":
        return "global"
    if mode == "dataset":
        return str(row["dataset"])
    return f"{row['dataset']}::{row['task_label']}"


def fit_target_stats(df: pd.DataFrame, idx: np.ndarray, target: str, mode: str) -> tuple[dict[str, tuple[float, float]], tuple[float, float]]:
    train = df.iloc[idx]
    global_mean = float(train[target].mean())
    global_std = float(train[target].std(ddof=0))
    if not np.isfinite(global_std) or global_std < 1e-8:
        global_std = 1.0
    stats = {}
    for key, part in train.groupby("scale_group"):
        mean = float(part[target].mean())
        std = float(part[target].std(ddof=0))
        if not np.isfinite(std) or std < 1e-8:
            std = global_std
        stats[str(key)] = (mean, std)
    return stats, (global_mean, global_std)


def target_to_scaled(df: pd.DataFrame, target: str, stats: dict[str, tuple[float, float]], global_stats: tuple[float, float]) -> np.ndarray:
    values = []
    for _, row in df.iterrows():
        mean, std = stats.get(str(row["scale_group"]), global_stats)
        values.append((float(row[target]) - mean) / std)
    return np.asarray(values, dtype="float32")


def inverse_target(values: np.ndarray, meta: pd.DataFrame, stats: dict[str, tuple[float, float]], global_stats: tuple[float, float]) -> np.ndarray:
    out = []
    for value, (_, row) in zip(values.reshape(-1), meta.iterrows()):
        mean, std = stats.get(str(row["scale_group"]), global_stats)
        out.append(float(value) * std + mean)
    return np.asarray(out, dtype="float64")


def prepare(df: pd.DataFrame, args, target: str) -> Prepared:
    df = df[df[target].notna()].copy()
    df["scale_group"] = df.apply(lambda row: scale_group(row, args.target_scaling), axis=1)
    train_idx, val_idx, test_idx = split_groups(df, args.seed, args.test_size, args.val_size)
    train_idx = subsample_train_groups(df, train_idx, args.train_fraction, args.seed)
    target_stats, global_stats = fit_target_stats(df, train_idx, target, args.target_scaling)

    features = select_features(df)
    if not features:
        raise ValueError("No numeric features available after filtering.")

    x = df[features].replace([np.inf, -np.inf], np.nan).fillna(0.0).astype("float32").to_numpy()
    y_scaled = target_to_scaled(df, target, target_stats, global_stats)
    t = df["task_id"].astype("int64").to_numpy()
    g = df["graph_id"].astype("int64").to_numpy()
    raw_time = df["time"].replace([np.inf, -np.inf], np.nan).fillna(0.0).astype("float32").to_numpy()
    time_max = float(np.nanmax(raw_time[train_idx])) if len(train_idx) else 1.0
    if not np.isfinite(time_max) or time_max < 1e-8:
        time_max = 1.0
    tau = np.clip(raw_time / time_max, 0.0, None).astype("float32")
    if "time_since_last_dose" in df.columns:
        raw_t_since = df["time_since_last_dose"].replace([np.inf, -np.inf], np.nan).fillna(0.0).astype("float32").to_numpy()
    else:
        raw_t_since = np.zeros(len(df), dtype="float32")
    tau_dose = np.clip(raw_t_since / time_max, 0.0, None).astype("float32")
    sx = StandardScaler()

    meta_cols = [
        "dataset", "drug", "task_label", "scale_group", "smiles_for_model", "graph_id",
        "has_molecule_graph", "global_subject_id", "split_group", "time", target,
    ]
    meta_cols = [col for col in meta_cols if col in df.columns]
    x_train_scaled = sx.fit_transform(x[train_idx])
    return Prepared(
        torch.tensor(x_train_scaled, dtype=torch.float32),
        torch.tensor(y_scaled[train_idx], dtype=torch.float32),
        torch.tensor(t[train_idx], dtype=torch.long),
        torch.tensor(g[train_idx], dtype=torch.long),
        torch.tensor(tau[train_idx], dtype=torch.float32),
        torch.tensor(sx.transform(x[val_idx]), dtype=torch.float32),
        torch.tensor(y_scaled[val_idx], dtype=torch.float32),
        torch.tensor(t[val_idx], dtype=torch.long),
        torch.tensor(g[val_idx], dtype=torch.long),
        torch.tensor(tau[val_idx], dtype=torch.float32),
        torch.tensor(sx.transform(x[test_idx]), dtype=torch.float32),
        torch.tensor(y_scaled[test_idx], dtype=torch.float32),
        torch.tensor(t[test_idx], dtype=torch.long),
        torch.tensor(g[test_idx], dtype=torch.long),
        torch.tensor(tau[test_idx], dtype=torch.float32),
        df.iloc[train_idx][meta_cols].reset_index(drop=True),
        df.iloc[val_idx][meta_cols].reset_index(drop=True),
        df.iloc[test_idx][meta_cols].reset_index(drop=True),
        sx,
        target_stats,
        global_stats,
        features,
        args.target_scaling,
        f"{args.molecular_mode}_{args.graph_encoder}_{args.no_mol_embedding}_no_mol",
        args.graph_tensors,
        args.graph_encoder,
        time_max,
        torch.tensor(tau_dose[train_idx], dtype=torch.float32),
        torch.tensor(tau_dose[val_idx], dtype=torch.float32),
        torch.tensor(tau_dose[test_idx], dtype=torch.float32),
    )


def evaluate(model, data: Prepared, split: str, device, multitask: bool):
    x = getattr(data, f"x_{split}")
    y = getattr(data, f"y_{split}")
    t = getattr(data, f"t_{split}")
    g = getattr(data, f"g_{split}")
    tau = getattr(data, f"tau_{split}")
    tau_dose = getattr(data, f"tau_dose_{split}")
    meta = getattr(data, f"meta_{split}")
    model.eval()
    with torch.no_grad():
        if multitask:
            pred_scaled = model(x.to(device), g.to(device), t.to(device), tau.to(device), tau_dose.to(device)).cpu().numpy()
        else:
            pred_scaled = model(x.to(device), g.to(device), tau.to(device), tau_dose.to(device)).cpu().numpy()
    pred = inverse_target(pred_scaled, meta, data.target_stats, data.global_target_stats)
    true = inverse_target(y.cpu().numpy(), meta, data.target_stats, data.global_target_stats)
    return true, pred, t.cpu().numpy(), meta


def train(df: pd.DataFrame, args, encoder: str, target: str, multitask: bool):
    data = prepare(df, args, target)
    device = torch.device(args.device)
    model = (
        MultiTaskModel(encoder, len(data.features), data.features, data.graph_tensors, args)
        if multitask
        else RegressionModel(encoder, len(data.features), data.features, data.graph_tensors, args)
    )
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loader = DataLoader(
        TensorDataset(data.x_train, data.y_train, data.t_train, data.g_train, data.tau_train, data.tau_dose_train),
        batch_size=min(args.batch_size, len(data.x_train)),
        shuffle=True,
    )
    best_state = None
    best_val = float("inf")
    patience_left = args.patience
    history = []
    for epoch in range(args.epochs):
        model.train()
        losses = []
        for xb, yb, tb, gb, taub, tau_dose_b in loader:
            xb, yb, tb, gb, taub, tau_dose_b = xb.to(device), yb.to(device), tb.to(device), gb.to(device), taub.to(device), tau_dose_b.to(device)
            opt.zero_grad()
            pred = model(xb, gb, tb, taub, tau_dose_b) if multitask else model(xb, gb, taub, tau_dose_b)
            loss = F.mse_loss(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))
        true, pred, _, _ = evaluate(model, data, "val", device, multitask)
        val_rmse = metrics(true, pred)["rmse"]
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_rmse": val_rmse})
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
    return model, data, history


def metric_rows(mode: str, encoder: str, target: str, model, data: Prepared, history, device, multitask: bool, args):
    rows = []
    true_val, pred_val, _, meta_val = evaluate(model, data, "val", device, multitask)
    true_test, pred_test, _, meta_test = evaluate(model, data, "test", device, multitask)
    for dataset in sorted(meta_test["dataset"].unique()):
        for task in sorted(meta_test.loc[meta_test["dataset"].eq(dataset), "task_label"].unique()):
            mask_test = meta_test["dataset"].eq(dataset) & meta_test["task_label"].eq(task)
            if not mask_test.any():
                continue
            mask_val = meta_val["dataset"].eq(dataset) & meta_val["task_label"].eq(task)
            val = metrics(true_val[mask_val.to_numpy()], pred_val[mask_val.to_numpy()]) if mask_val.any() else {"mse": np.nan, "rmse": np.nan, "mae": np.nan, "r2": np.nan}
            test = metrics(true_test[mask_test.to_numpy()], pred_test[mask_test.to_numpy()])
            train_mask = data.meta_train["dataset"].eq(dataset) & data.meta_train["task_label"].eq(task)
            rows.append({
                "dataset": dataset,
                "mode": mode,
                "encoder": encoder,
                "task": task,
                "target": target,
                "n_train": int(train_mask.sum()),
                "n_val": int(mask_val.sum()),
                "n_test": int(mask_test.sum()),
                "epochs_trained": len(history),
                "n_features": len(data.features),
                "mol_representation": data.mol_representation,
                "graph_encoder": data.graph_encoder,
                "graph_dim": model.graph_encoder.graph_dim,
                "dynamics_model": f"{data.mol_representation}_{model.dynamics_mode}_dose_{int(bool(args.include_dose_history))}_film_{int(bool(model.use_film))}",
                "n_euler_steps": model.ode_steps,
                "physics_lambda": float(torch.clamp(model.lambda_physics.detach().cpu(), 0.0, 1.0).item()),
                "time_max_train": data.time_max,
                "target_scaling": data.target_scaling,
                **{f"val_{k}": v for k, v in val.items()},
                **{f"test_{k}": v for k, v in test.items()},
            })
    return rows


def prediction_rows(mode: str, encoder: str, target: str, model, data: Prepared, device, multitask: bool, args) -> list[dict]:
    rows = []
    for split in ["val", "test"]:
        true, pred, _, meta = evaluate(model, data, split, device, multitask)
        for i, (_, row) in enumerate(meta.reset_index(drop=True).iterrows()):
            rows.append({
                "split": split,
                "dataset": row.get("dataset"),
                "drug": row.get("drug"),
                "task": row.get("task_label"),
                "mode": mode,
                "encoder": encoder,
                "target": target,
                "scale_group": row.get("scale_group"),
                "global_subject_id": row.get("global_subject_id"),
                "split_group": row.get("split_group"),
                "time": row.get("time"),
                "graph_id": row.get("graph_id"),
                "has_molecule_graph": row.get("has_molecule_graph"),
                "y_true": float(true[i]),
                "y_pred": float(pred[i]),
                "residual": float(pred[i] - true[i]),
                "abs_error": float(abs(pred[i] - true[i])),
                "squared_error": float((pred[i] - true[i]) ** 2),
                "mol_representation": data.mol_representation,
                "graph_encoder": data.graph_encoder,
                "dynamics_model": f"{data.mol_representation}_{model.dynamics_mode}_dose_{int(bool(args.include_dose_history))}_film_{int(bool(model.use_film))}",
                "target_scaling": data.target_scaling,
            })
    return rows


def add_pk_context(df: pd.DataFrame, pk_model, pk_data: Prepared, args) -> pd.DataFrame:
    features = pk_data.features
    x = df.reindex(columns=features).replace([np.inf, -np.inf], np.nan).fillna(0.0).astype("float32").to_numpy()
    x_scaled = pk_data.scaler_x.transform(x)
    graph_id = torch.tensor(df["graph_id"].astype("int64").to_numpy(), dtype=torch.long)
    raw_time = df["time"].replace([np.inf, -np.inf], np.nan).fillna(0.0).astype("float32").to_numpy()
    tau = torch.tensor(np.clip(raw_time / pk_data.time_max, 0.0, None), dtype=torch.float32)
    with torch.no_grad():
        pred_scaled = pk_model(
            torch.tensor(x_scaled, dtype=torch.float32).to(args.device),
            graph_id.to(args.device),
            tau.to(args.device),
        ).cpu().numpy()  # tau_dose defaults to zeros in RegressionModel.forward
    meta = df[["dataset", "drug", "task_label", args.target]].copy().reset_index(drop=True)
    if args.target_scaling == "global":
        meta["scale_group"] = "global"
    elif args.target_scaling == "dataset":
        meta["scale_group"] = meta["dataset"].astype(str)
    else:
        meta["scale_group"] = meta["dataset"].astype(str) + "::pk"
    out = df.copy()
    out["pk_context_pred"] = inverse_target(pred_scaled, meta, pk_data.target_stats, pk_data.global_target_stats)
    return out


def load_pooled(args) -> pd.DataFrame:
    df = pd.read_csv(args.data_path, low_memory=False)
    df["task_label"] = df["target_type"].map(normalize_task)
    df = df[df["task_label"].isin(TASK_TO_ID)].copy()
    if args.tasks:
        df = df[df["task_label"].isin(args.tasks)].copy()
    df["task_id"] = df["task_label"].map(TASK_TO_ID).astype(int)
    if "smiles_for_model" not in df.columns:
        df["smiles_for_model"] = np.nan
    has_smiles = df["smiles_for_model"].notna() & df["smiles_for_model"].astype(str).str.strip().ne("")
    valid_smiles = []
    for value in sorted(df.loc[has_smiles, "smiles_for_model"].astype(str).unique()):
        valid_smiles.append(validate_smiles(value))
    unique_smiles = sorted(set(valid_smiles))
    smiles_to_id = {smiles: i for i, smiles in enumerate(unique_smiles)}
    args.graph_tensors = [smiles_to_graph(smiles) for smiles in unique_smiles]
    # graph_id 0 is reserved for the learned NO_MOL embedding.
    df["has_molecule_graph"] = 0.0
    df["graph_id"] = 0
    if unique_smiles:
        smiles_text = df["smiles_for_model"].astype(str)
        mapped = smiles_text.map({smiles: i + 1 for smiles, i in smiles_to_id.items()})
        mol_mask = mapped.notna()
        df.loc[mol_mask, "graph_id"] = mapped.loc[mol_mask].astype(int)
        df.loc[mol_mask, "has_molecule_graph"] = 1.0
    if args.include_dose_history:
        df = add_dose_history_features(df, args.dose_windows)
    df = add_indicator_features(df, args.include_dataset_indicator, args.include_drug_indicator)
    if args.datasets:
        df = df[df["dataset"].isin(args.datasets)].copy()
    return df.reset_index(drop=True)


def run(args) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    raw = load_pooled(args)
    rows = []
    pred_rows = []
    device = torch.device(args.device)
    for encoder in args.encoders:
        if "independent" in args.modes:
            for task in args.tasks:
                part = raw[raw["task_label"] == task].copy()
                if len(part) < args.min_rows:
                    continue
                model, data, history = train(part, args, encoder, args.target, multitask=False)
                rows.extend(metric_rows("independent", encoder, args.target, model, data, history, device, False, args))
                if args.save_predictions:
                    pred_rows.extend(prediction_rows("independent", encoder, args.target, model, data, device, False, args))

        if "multi_task" in args.modes and len(raw) >= args.min_rows:
            model, data, history = train(raw, args, encoder, args.target, multitask=True)
            rows.extend(metric_rows("multi_task", encoder, args.target, model, data, history, device, True, args))
            if args.save_predictions:
                pred_rows.extend(prediction_rows("multi_task", encoder, args.target, model, data, device, True, args))

        if "cascade" in args.modes:
            pk = raw[raw["task_label"] == "pk"].copy()
            pd_part = raw[raw["task_label"] == "pd"].copy()
            if len(pk) >= args.min_rows:
                pk_model, pk_data, pk_history = train(pk, args, encoder, args.target, multitask=False)
                rows.extend(metric_rows("cascade", encoder, args.target, pk_model, pk_data, pk_history, device, False, args))
                if args.save_predictions:
                    pred_rows.extend(prediction_rows("cascade", encoder, args.target, pk_model, pk_data, device, False, args))
                if len(pd_part) >= args.min_rows:
                    pd_with_context = add_pk_context(pd_part, pk_model, pk_data, args)
                    pd_model, pd_data, pd_history = train(pd_with_context, args, encoder, args.target, multitask=False)
                    rows.extend(metric_rows("cascade", encoder, args.target, pd_model, pd_data, pd_history, device, False, args))
                    if args.save_predictions:
                        pred_rows.extend(prediction_rows("cascade", encoder, args.target, pd_model, pd_data, device, False, args))
    pred_df = pd.DataFrame(pred_rows) if args.save_predictions else None
    return pd.DataFrame(rows), pred_df


def parse_args():
    parser = argparse.ArgumentParser(description="MolPK-ODE: molecular graph-informed physics-based ODE for pharmacokinetic prediction")
    parser.add_argument("--data-path", default=str(DATA_PATH))
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--modes", nargs="*", default=["independent", "multi_task", "cascade"], choices=["independent", "multi_task", "cascade"])
    parser.add_argument("--encoders", nargs="*", default=["mlp", "resmlp", "cnn", "lstm", "gru", "transformer", "moe"], choices=["mlp", "resmlp", "cnn", "lstm", "gru", "transformer", "moe"])
    parser.add_argument("--tasks", nargs="*", default=["pk", "pd"], choices=["pk", "pd"])
    parser.add_argument("--target", default="target_log_dv", choices=["target_dv", "target_log_dv"])
    parser.add_argument("--target-scaling", default="dataset_task", choices=["global", "dataset", "dataset_task"])
    parser.add_argument("--include-dataset-indicator", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-drug-indicator", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-dose-history", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dose-windows", nargs="*", type=float, default=[24.0, 48.0, 72.0, 168.0])
    parser.add_argument("--molecular-mode", default="optional_graph", choices=["optional_graph", "no_mol_only"])
    parser.add_argument("--no-mol-embedding", default="learned", choices=["learned", "zero"])
    parser.add_argument("--dynamics-mode", default="physics", choices=["physics", "generic", "none"])
    parser.add_argument("--use-film", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save-predictions", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--graph-encoder", default="gat", choices=["gat", "gcn"])
    parser.add_argument("--graph-dim", type=int, default=32)
    parser.add_argument("--graph-hidden", type=int, default=16)
    parser.add_argument("--graph-heads", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--num-experts", type=int, default=4)
    parser.add_argument("--n-euler-steps", type=int, default=20)
    parser.add_argument("--physics-lambda-init", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--val-size", type=float, default=0.2)
    parser.add_argument("--train-fraction", type=float, default=1.0,
                        help="Fraction of training groups to keep for sample-efficiency experiments")
    parser.add_argument("--min-rows", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", default=str(OUT_DIR))
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results, predictions = run(args)
    results = results.sort_values(["dataset", "task", "mode", "test_rmse"]).reset_index(drop=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_dir / "molpkode_results.csv", index=False)
    if predictions is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        predictions.to_csv(out_dir / "molpkode_predictions.csv", index=False)
    config = {k: v for k, v in vars(args).items() if k != "graph_tensors"}
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "run_config.json", "w") as f:
        json.dump(config, f, indent=2)
    print(results.to_string(index=False))
    print(f"Saved: {out_dir / 'molpkode_results.csv'}")


if __name__ == "__main__":
    main()
