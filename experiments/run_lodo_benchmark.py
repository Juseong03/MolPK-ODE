"""
Leave-One-Drug-Out (LODO) PK prediction experiment.

For each held-out drug:
  - Train on all other drugs (no drug/dataset identity indicators)
  - Test on all patients of the held-out drug
  - Compare molecular representations: graph_gat, graph_gcn, no_mol, morgan_fp

This is the correct evaluation for "does molecular information enable
generalization to new, unseen drugs?"
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from models.graph_layers import SimpleGAT, SimpleGCN
from models.ode_utils import GraphConditionedLatentDynamics
from utils.graph_utils import smiles_to_graph

DATA_PATH = PROJECT_ROOT / "data" / "model_datasets" / "pooled" / "pk_primary_smiles_strict.csv"
OUT_DIR = PROJECT_ROOT / "results" / "pk_lodo"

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
MOL_REPR_CHOICES = ["graph_gat", "graph_gcn", "no_mol", "morgan_fp", "chemberta", "rdkit_desc",
                    "tanimoto_proto", "unimol"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true, y_pred = y_true.reshape(-1), y_pred.reshape(-1)
    diff = y_pred - y_true
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mae = float(np.mean(np.abs(diff)))
    denom = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - float(np.sum(diff ** 2)) / (denom + 1e-12)
    return {"rmse": rmse, "mae": mae, "r2": r2}


# ─── Morgan fingerprint ─────────────────────────────────────────────────────

def smiles_to_morgan(smiles: str, n_bits: int = 1024, radius: int = 2) -> np.ndarray:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(n_bits, dtype="float32")
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    return np.array(fp, dtype="float32")


def compute_tanimoto_proto_embeddings(drugs: list[str],
                                      smiles_map: dict[str, str]) -> torch.Tensor:
    """
    Tanimoto prototype embedding: for each drug d, its representation is the
    vector of Tanimoto similarities to all other N-1 drugs (Morgan FP, r=2).

    Returns a FloatTensor of shape [N_drugs, N_drugs-1].
    Row i (0-based) = similarities of drug i to drugs [0..i-1, i+1..N-1].
    """
    fps = []
    for d in drugs:
        mol = Chem.MolFromSmiles(smiles_map[d])
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048) if mol else None
        fps.append(fp)

    n = len(drugs)
    mat = np.zeros((n, n - 1), dtype="float32")
    for i in range(n):
        j_col = 0
        for j in range(n):
            if j == i:
                continue
            if fps[i] is not None and fps[j] is not None:
                mat[i, j_col] = DataStructs.TanimotoSimilarity(fps[i], fps[j])
            j_col += 1

    print(f"[tanimoto_proto] Prototype matrix: {mat.shape}, "
          f"mean={mat.mean():.3f}, max={mat.max():.3f}")
    return torch.tensor(mat)


# ─── RDKit physicochemical descriptors ──────────────────────────────────────

def smiles_to_rdkit_desc(smiles: str) -> np.ndarray:
    """
    Compute 200 RDKit physicochemical descriptors.
    Returns NaN-imputed float32 array. Provides richer structural info than
    Morgan fingerprints (counts/continuous values vs. binary bits).
    """
    from rdkit.Chem import Descriptors
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(len(Descriptors.descList), dtype="float32")
    vals = []
    for _, fn in Descriptors.descList:
        try:
            v = fn(mol)
            vals.append(float(v) if np.isfinite(float(v)) else 0.0)
        except Exception:
            vals.append(0.0)
    return np.array(vals, dtype="float32")


RDKIT_DESC_DIM: int | None = None  # set at runtime


def get_rdkit_desc_dim() -> int:
    global RDKIT_DESC_DIM
    if RDKIT_DESC_DIM is None:
        from rdkit.Chem import Descriptors
        RDKIT_DESC_DIM = len(Descriptors.descList)
    return RDKIT_DESC_DIM


# ─── Feature selection ───────────────────────────────────────────────────────

def select_features(df: pd.DataFrame, extra_blocked: set | None = None) -> list[str]:
    """Select numeric features, excluding ID/target/molecule columns and indicators."""
    blocked = ID_COLS | TARGET_COLS | MOLECULE_COLS | {
        "task_label", "task_id", "scale_group", "graph_id", "time",
        "has_molecule_graph",
    }
    if extra_blocked:
        blocked |= extra_blocked
    # Also exclude any one-hot indicator columns (dataset_*, drug_*)
    features = []
    for col in df.columns:
        if col in blocked:
            continue
        if col.startswith("dataset_") or col.startswith("drug_"):
            continue  # no drug/dataset indicators in LODO
        if pd.api.types.is_numeric_dtype(df[col]) and df[col].notna().sum() > 0:
            if df[col].nunique(dropna=True) > 1:
                features.append(col)
    return features


# ─── LODO split ─────────────────────────────────────────────────────────────

def lodo_split(df: pd.DataFrame, test_drug: str, val_size: float, seed: int):
    """
    Split by drug: train/val on all drugs except test_drug, test on test_drug.
    Val is a patient-level split within training drugs.
    """
    train_val = df[df["dataset"] != test_drug].copy()
    test = df[df["dataset"] == test_drug].copy()

    if len(train_val) == 0:
        raise ValueError(f"No training data after excluding {test_drug}")
    if len(test) == 0:
        raise ValueError(f"No test data for drug {test_drug}")

    # Patient-level val split within training drugs
    groups = train_val["split_group"].fillna(train_val["global_subject_id"]).astype(str)
    idx = np.arange(len(train_val))
    gss = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
    train_sub, val_sub = next(gss.split(idx, groups=groups))

    train = train_val.iloc[train_sub].copy().reset_index(drop=True)
    val = train_val.iloc[val_sub].copy().reset_index(drop=True)
    test = test.reset_index(drop=True)
    return train, val, test


# ─── ChemBERTa precomputed embeddings ───────────────────────────────────────

def load_chemberta_embeddings(smiles_list: list[str], model_name: str, device_str: str) -> torch.Tensor:
    """
    Precompute frozen ChemBERTa [CLS] embeddings for all drug SMILES.
    Returns CPU tensor of shape [N_drugs, hidden_dim].
    ChemBERTa is freed from GPU after this call.
    """
    from transformers import AutoTokenizer, AutoModel
    device = torch.device(device_str)
    print(f"[chemberta] Loading {model_name} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    bert_model = AutoModel.from_pretrained(model_name).eval().to(device)

    embeddings = []
    with torch.no_grad():
        for smi in smiles_list:
            enc = tokenizer(smi, return_tensors="pt", padding=True, truncation=True, max_length=512)
            enc = {k: v.to(device) for k, v in enc.items()}
            out = bert_model(**enc)
            cls_emb = out.last_hidden_state[:, 0, :].squeeze(0).cpu()  # [hidden_dim]
            embeddings.append(cls_emb)

    del bert_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    result = torch.stack(embeddings)  # [N_drugs, hidden_dim]
    print(f"[chemberta] Embeddings precomputed: {result.shape}")
    return result


# ─── Uni-Mol precomputed embeddings ─────────────────────────────────────────

def load_unimol_embeddings(smiles_list: list[str]) -> torch.Tensor:
    """
    Precompute frozen Uni-Mol [CLS] embeddings for all drug SMILES.
    Uni-Mol generates 3D conformers internally and returns 512-dim embeddings.
    Returns CPU tensor of shape [N_drugs, 512].
    """
    from unimol_tools import UniMolRepr
    print("[unimol] Loading Uni-Mol (mol_pre_all_h_220816) ...")
    clf = UniMolRepr(data_type="molecule", remove_hs=False)
    reprs = clf.get_repr(smiles_list, return_atomic_reprs=False)  # list of (512,) arrays
    result = torch.tensor(np.array(reprs), dtype=torch.float32)  # [N_drugs, 512]
    print(f"[unimol] Embeddings precomputed: {result.shape}")
    return result


# ─── Graph utilities ─────────────────────────────────────────────────────────

def build_graph_tensors(smiles_list: list[str]) -> list[tuple[torch.Tensor, torch.Tensor]]:
    return [smiles_to_graph(s) for s in smiles_list]


# ─── Encoders ────────────────────────────────────────────────────────────────

class ResBlock(nn.Module):
    def __init__(self, hidden: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden, hidden),
        )
    def forward(self, x): return x + self.net(x)


class ResMLPEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden: int, depth: int, dropout: float):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU())
        self.blocks = nn.Sequential(*[ResBlock(hidden, dropout) for _ in range(depth)])
        self.norm = nn.LayerNorm(hidden)
        self.out_dim = hidden
    def forward(self, x): return self.norm(self.blocks(self.stem(x)))


class MLPEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden: int, depth: int, dropout: float):
        super().__init__()
        layers, d = [], in_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout)]
            d = hidden
        self.net = nn.Sequential(*layers)
        self.out_dim = hidden
    def forward(self, x): return self.net(x)


def build_encoder(name: str, in_dim: int, args) -> nn.Module:
    if name == "resmlp":
        return ResMLPEncoder(in_dim, args.hidden, args.depth, args.dropout)
    return MLPEncoder(in_dim, args.hidden, args.depth, args.dropout)


class MolecularGraphEncoder(nn.Module):
    def __init__(self, kind: str, graph_dim: int, graph_hidden: int, n_heads: int):
        super().__init__()
        self.kind = kind
        if kind == "gat":
            self.gnn = SimpleGAT(10, graph_hidden, graph_dim, nheads=n_heads)
        else:
            self.gnn = SimpleGCN(10, graph_hidden, graph_dim)

    def forward_one(self, nodes: torch.Tensor, adj: torch.Tensor, device: torch.device) -> torch.Tensor:
        nodes, adj = nodes.to(device), adj.to(device)
        out = self.gnn(nodes, adj)  # [N_atoms, graph_dim]
        return out.mean(dim=0)  # [graph_dim]


class LODOModel(nn.Module):
    """MolConcODE model for LODO: supports graph, no_mol, morgan_fp, and chemberta representations."""

    def __init__(self, in_dim: int, graph_tensors: list, args,
                 chemberta_embeddings: torch.Tensor | None = None,
                 tanimoto_proto_embeddings: torch.Tensor | None = None,
                 unimol_embeddings: torch.Tensor | None = None):
        super().__init__()
        self.mol_repr = args.mol_repr
        self.dynamics_mode = args.dynamics_mode
        self.use_film = args.use_film
        self.graph_tensors = graph_tensors
        self.ode_steps = args.n_euler_steps

        # Molecular representation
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
            # Frozen precomputed embeddings + learned projection
            assert chemberta_embeddings is not None, "chemberta_embeddings required for mol_repr=chemberta"
            self.register_buffer("chemberta_cache", chemberta_embeddings)  # [N_drugs, bert_dim]
            self.chemberta_proj = nn.Linear(chemberta_embeddings.shape[1], args.graph_dim, bias=False)
            self.no_mol_emb = nn.Parameter(torch.zeros(args.graph_dim))
            nn.init.normal_(self.no_mol_emb, 0.0, 0.02)
            self.graph_encoder = None
            mol_dim = args.graph_dim
        elif self.mol_repr == "unimol":
            # Frozen Uni-Mol 3D-conformer embeddings + learned projection
            assert unimol_embeddings is not None, "unimol_embeddings required for mol_repr=unimol"
            self.register_buffer("unimol_cache", unimol_embeddings)  # [N_drugs, 512]
            self.unimol_proj = nn.Linear(unimol_embeddings.shape[1], args.graph_dim, bias=False)
            self.no_mol_emb = nn.Parameter(torch.zeros(args.graph_dim))
            nn.init.normal_(self.no_mol_emb, 0.0, 0.02)
            self.graph_encoder = None
            mol_dim = args.graph_dim
        elif self.mol_repr == "tanimoto_proto":
            # Tanimoto similarity to each other drug → linear projection → graph_dim
            assert tanimoto_proto_embeddings is not None, "tanimoto_proto_embeddings required"
            self.register_buffer("tanimoto_cache", tanimoto_proto_embeddings)  # [N, N-1]
            proto_dim = tanimoto_proto_embeddings.shape[1]
            self.tanimoto_proj = nn.Linear(proto_dim, args.graph_dim, bias=False)
            self.no_mol_emb = nn.Parameter(torch.zeros(args.graph_dim))
            nn.init.normal_(self.no_mol_emb, 0.0, 0.02)
            self.graph_encoder = None
            mol_dim = args.graph_dim
        else:  # morgan_fp / rdkit_desc — descriptor already in tabular features
            self.graph_encoder = None
            self.no_mol_emb = None
            mol_dim = 0

        self.tab_encoder = build_encoder(args.encoder, in_dim, args)
        self.cond_dim = mol_dim

        fusion_dim = self.tab_encoder.out_dim + self.cond_dim + (1 if self.cond_dim > 0 else 0)
        self.init_fusion = nn.Sequential(
            nn.LayerNorm(fusion_dim), nn.Linear(fusion_dim, args.hidden), nn.ReLU(), nn.Dropout(args.dropout),
        )

        self.dynamics = GraphConditionedLatentDynamics(
            hidden=args.hidden,
            cond_dim=self.cond_dim,
            dropout=args.dropout,
            dynamics_mode=args.dynamics_mode,
            physics_lambda_init=args.physics_lambda_init,
            use_film=args.use_film,
        )
        self.lambda_physics = self.dynamics.lambda_physics
        self.ode_norm = nn.LayerNorm(args.hidden)
        self.head = nn.Linear(args.hidden, 1)
        self._mol_dim = mol_dim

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
            # Clamp to valid index range (graph_id=0 → fallback to index 0, overwritten below)
            idx = (graph_id - 1).clamp(min=0)
            raw = self.chemberta_cache[idx]          # [B, bert_dim], on device via buffer
            proj = self.chemberta_proj(raw)           # [B, graph_dim]
            # Replace unknown-drug rows with learned fallback
            if (~has_mol_mask).any():
                proj = proj.clone()
                proj[~has_mol_mask] = self.no_mol_emb.to(device)
            has_mol = has_mol_mask.float().view(-1, 1)
            return proj, has_mol
        if self.mol_repr == "unimol":
            has_mol_mask = (graph_id > 0).to(device)
            idx = (graph_id - 1).clamp(min=0)
            raw = self.unimol_cache[idx]             # [B, 512], on device via buffer
            proj = self.unimol_proj(raw)              # [B, graph_dim]
            if (~has_mol_mask).any():
                proj = proj.clone()
                proj[~has_mol_mask] = self.no_mol_emb.to(device)
            has_mol = has_mol_mask.float().view(-1, 1)
            return proj, has_mol
        if self.mol_repr == "tanimoto_proto":
            has_mol_mask = (graph_id > 0).to(device)
            idx = (graph_id - 1).clamp(min=0)
            raw = self.tanimoto_cache[idx]           # [B, N_drugs-1], on device via buffer
            proj = self.tanimoto_proj(raw)            # [B, graph_dim]
            if (~has_mol_mask).any():
                proj = proj.clone()
                proj[~has_mol_mask] = self.no_mol_emb.to(device)
            has_mol = has_mol_mask.float().view(-1, 1)
            return proj, has_mol
        return None, None  # morgan_fp: already in x

    def forward(self, x: torch.Tensor, graph_id: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        tab = self.tab_encoder(x)
        if self.cond_dim > 0:
            mol, has_mol = self._get_mol_emb(graph_id, x.device)
            cond = mol
            h = self.init_fusion(torch.cat([tab, cond, has_mol], dim=1))
            h = self.dynamics.initialize_state(h, cond, has_mol)
        else:
            h = self.init_fusion(tab)
            cond = torch.zeros(len(x), 0, device=x.device)

        if self.dynamics_mode == "none":
            return self.head(self.ode_norm(h)).squeeze(-1)

        h = self.dynamics.evolve(h, cond, tau, self.ode_steps)
        return self.head(self.ode_norm(h)).squeeze(-1)


# ─── Data preparation ────────────────────────────────────────────────────────

@dataclass
class LODOData:
    x_train: torch.Tensor
    y_train: torch.Tensor
    g_train: torch.Tensor
    tau_train: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor
    g_val: torch.Tensor
    tau_val: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor
    g_test: torch.Tensor
    tau_test: torch.Tensor
    meta_test: pd.DataFrame
    scaler_x: StandardScaler
    global_mean: float
    global_std: float
    features: list[str]
    time_max: float


def prepare_lodo(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame,
                 target: str, args, smiles_to_id: dict[str, int],
                 morgan_fps: dict[str, np.ndarray] | None = None,
                 rdkit_descs: dict[str, np.ndarray] | None = None) -> LODOData:
    """Prepare tensors for LODO evaluation."""

    def add_mol_cols(df: pd.DataFrame, feat_dict: dict[str, np.ndarray],
                     prefix: str, n_feats: int) -> pd.DataFrame:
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

    # Features (no drug/dataset indicators)
    features = select_features(train_df)
    if not features:
        raise ValueError("No numeric features found.")

    # Graph IDs (0 = NO_MOL / unknown)
    def graph_ids(df: pd.DataFrame) -> np.ndarray:
        return df["dataset"].astype(str).map(lambda d: smiles_to_id.get(d, 0)).to_numpy(dtype="int64")

    # Target scaling: fit on train only, apply globally (test drug stats unknown)
    train_y = train_df[target].dropna()
    g_mean = float(train_y.mean())
    g_std = float(train_y.std(ddof=0))
    if not np.isfinite(g_std) or g_std < 1e-8:
        g_std = 1.0

    def scale_y(df: pd.DataFrame) -> np.ndarray:
        return ((df[target].fillna(g_mean) - g_mean) / g_std).to_numpy(dtype="float32")

    def inv_y(y: np.ndarray) -> np.ndarray:
        return y * g_std + g_mean

    # Time normalisation (fit on train)
    raw_time_train = train_df["time"].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype="float32")
    time_max = float(np.nanmax(raw_time_train)) if len(raw_time_train) else 1.0
    if not np.isfinite(time_max) or time_max < 1e-8:
        time_max = 1.0

    def tau(df: pd.DataFrame) -> np.ndarray:
        t = df["time"].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype="float32")
        return np.clip(t / time_max, 0.0, None)

    # Feature scaling
    sx = StandardScaler()
    x_tr = train_df[features].replace([np.inf, -np.inf], np.nan).fillna(0.0).astype("float32").to_numpy()
    x_va = val_df[features].replace([np.inf, -np.inf], np.nan).fillna(0.0).astype("float32").to_numpy()
    x_te = test_df[features].replace([np.inf, -np.inf], np.nan).fillna(0.0).astype("float32").to_numpy()

    meta_cols = [c for c in ("dataset", "drug", "global_subject_id", "split_group", "time", target) if c in test_df.columns]

    return LODOData(
        x_train=torch.tensor(sx.fit_transform(x_tr), dtype=torch.float32),
        y_train=torch.tensor(scale_y(train_df), dtype=torch.float32),
        g_train=torch.tensor(graph_ids(train_df), dtype=torch.long),
        tau_train=torch.tensor(tau(train_df), dtype=torch.float32),
        x_val=torch.tensor(sx.transform(x_va), dtype=torch.float32),
        y_val=torch.tensor(scale_y(val_df), dtype=torch.float32),
        g_val=torch.tensor(graph_ids(val_df), dtype=torch.long),
        tau_val=torch.tensor(tau(val_df), dtype=torch.float32),
        x_test=torch.tensor(sx.transform(x_te), dtype=torch.float32),
        y_test=torch.tensor(scale_y(test_df), dtype=torch.float32),
        g_test=torch.tensor(graph_ids(test_df), dtype=torch.long),
        tau_test=torch.tensor(tau(test_df), dtype=torch.float32),
        meta_test=test_df[meta_cols].reset_index(drop=True),
        scaler_x=sx,
        global_mean=g_mean,
        global_std=g_std,
        features=features,
        time_max=time_max,
    )


# ─── Training ────────────────────────────────────────────────────────────────

def train_lodo(data: LODOData, graph_tensors: list, args,
               chemberta_embeddings: torch.Tensor | None = None,
               tanimoto_proto_embeddings: torch.Tensor | None = None,
               unimol_embeddings: torch.Tensor | None = None) -> LODOModel:
    device = torch.device(args.device)
    args.feature_names = data.features
    model = LODOModel(len(data.features), graph_tensors, args,
                      chemberta_embeddings=chemberta_embeddings,
                      tanimoto_proto_embeddings=tanimoto_proto_embeddings,
                      unimol_embeddings=unimol_embeddings).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loader = DataLoader(
        TensorDataset(data.x_train, data.y_train, data.g_train, data.tau_train),
        batch_size=min(args.batch_size, len(data.x_train)), shuffle=True,
    )
    best_val = float("inf")
    best_state = None
    patience_left = args.patience

    for epoch in range(args.epochs):
        model.train()
        for xb, yb, gb, tb in loader:
            xb, yb, gb, tb = xb.to(device), yb.to(device), gb.to(device), tb.to(device)
            opt.zero_grad()
            F.mse_loss(model(xb, gb, tb), yb).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            pred_val = model(data.x_val.to(device), data.g_val.to(device), data.tau_val.to(device)).cpu().numpy()
        val_rmse = float(np.sqrt(np.mean((pred_val - data.y_val.numpy()) ** 2)))
        if val_rmse < best_val - 1e-8:
            best_val = val_rmse
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_left = args.patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    if best_state:
        model.load_state_dict(best_state)
    return model


def evaluate_lodo(model: LODOModel, data: LODOData, args) -> tuple[np.ndarray, np.ndarray]:
    device = torch.device(args.device)
    model.eval()
    with torch.no_grad():
        pred_scaled = model(data.x_test.to(device), data.g_test.to(device), data.tau_test.to(device)).cpu().numpy()
    true_scaled = data.y_test.numpy()
    # Inverse scale
    pred = pred_scaled * data.global_std + data.global_mean
    true = true_scaled * data.global_std + data.global_mean
    return true, pred


# ─── Main run ────────────────────────────────────────────────────────────────

def run(args) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(args.data_path, low_memory=False)
    # Keep only PK rows
    df["task_label"] = df["target_type"].astype(str).str.lower().apply(
        lambda x: "pk" if x.startswith("pk") else ("pd" if x.startswith("pd") else None)
    )
    df = df[df["task_label"] == "pk"].copy()

    # Validate SMILES
    from experiments.train_molpkode import (
        validate_smiles, add_dose_history_features,
    )
    has_smiles = df["smiles_for_model"].notna() & df["smiles_for_model"].astype(str).str.strip().ne("")
    df = df[has_smiles].copy()

    unique_smiles_map: dict[str, str] = {}  # dataset → SMILES
    for _, row in df[["dataset", "smiles_for_model"]].drop_duplicates("dataset").iterrows():
        try:
            smi = validate_smiles(str(row["smiles_for_model"]))
            unique_smiles_map[row["dataset"]] = smi
        except ValueError:
            pass
    df = df[df["dataset"].isin(unique_smiles_map)].copy()

    # all_drugs: ALL drugs with valid SMILES — used for graph_id mapping and mol embeddings
    # lodo_drugs: subset to iterate over in LODO (may be filtered via --test-drugs)
    all_drugs = sorted(unique_smiles_map.keys())
    lodo_drugs = all_drugs
    if args.test_drugs:
        requested = [drug for drug in args.test_drugs if drug in unique_smiles_map]
        if not requested:
            raise ValueError(f"No requested test drugs found in benchmark: {args.test_drugs}")
        lodo_drugs = requested
    print(f"[lodo] drugs with valid SMILES: {all_drugs}")
    if lodo_drugs != all_drugs:
        print(f"[lodo] LODO test subset: {lodo_drugs}")

    # Build graph tensors (index 1-based; 0 = NO_MOL) — always over all_drugs
    all_smiles = [unique_smiles_map[d] for d in all_drugs]
    graph_tensors = build_graph_tensors(all_smiles)
    smiles_to_id = {d: i + 1 for i, d in enumerate(all_drugs)}
    df["graph_id"] = df["dataset"].map(smiles_to_id).fillna(0).astype(int)

    # Morgan fingerprints (for morgan_fp mode)
    morgan_fps = {d: smiles_to_morgan(unique_smiles_map[d], args.morgan_bits) for d in all_drugs} \
        if args.mol_repr == "morgan_fp" else None

    # RDKit descriptors (for rdkit_desc mode)
    rdkit_descs = None
    if args.mol_repr == "rdkit_desc":
        print("[lodo] Computing RDKit descriptors ...")
        rdkit_descs = {d: smiles_to_rdkit_desc(unique_smiles_map[d]) for d in all_drugs}
        n_desc = get_rdkit_desc_dim()
        print(f"[lodo] RDKit descriptor dim: {n_desc}")

    # ChemBERTa: precompute frozen embeddings once for all drug SMILES
    chemberta_embeddings = None
    if args.mol_repr == "chemberta":
        chemberta_embeddings = load_chemberta_embeddings(all_smiles, args.chemberta_model, args.device)

    # Tanimoto prototype: precompute pairwise similarity matrix over ALL drugs
    tanimoto_proto_embeddings = None
    if args.mol_repr == "tanimoto_proto":
        tanimoto_proto_embeddings = compute_tanimoto_proto_embeddings(all_drugs, unique_smiles_map)

    # Uni-Mol: precompute frozen 3D-conformer embeddings once for all drug SMILES
    unimol_embeddings = None
    if args.mol_repr == "unimol":
        unimol_embeddings = load_unimol_embeddings(all_smiles)

    # Dose history features (requires dose event rows present)
    if args.include_dose_history:
        df = add_dose_history_features(df, args.dose_windows)

    # Keep only rows with a valid target (drop dose events / MDV=1 rows)
    if "has_target" in df.columns:
        df = df[df["has_target"] == 1].copy()
    else:
        df = df[df[args.target].notna()].copy()

    rows, pred_rows = [], []

    for test_drug in lodo_drugs:
        print(f"\n[lodo] === test_drug={test_drug} | mol_repr={args.mol_repr} ===")
        train_df, val_df, test_df = lodo_split(df, test_drug, args.val_size, args.seed)
        print(f"[lodo]   train={len(train_df)} val={len(val_df)} test={len(test_df)}")

        # Prepare data
        data = prepare_lodo(train_df, val_df, test_df, args.target, args,
                            smiles_to_id, morgan_fps, rdkit_descs)

        # Train
        model = train_lodo(data, graph_tensors, args,
                           chemberta_embeddings=chemberta_embeddings,
                           tanimoto_proto_embeddings=tanimoto_proto_embeddings,
                           unimol_embeddings=unimol_embeddings)

        # Evaluate
        true, pred = evaluate_lodo(model, data, args)
        m = metrics(true, pred)
        print(f"[lodo]   test_rmse={m['rmse']:.4f} test_mae={m['mae']:.4f} test_r2={m['r2']:.4f}")

        row = {
            "test_drug": test_drug,
            "mol_repr": args.mol_repr,
            "encoder": args.encoder,
            "dynamics_mode": args.dynamics_mode,
            "seed": args.seed,
            "n_train_drugs": len(all_drugs) - 1,
            "n_train": len(train_df),
            "n_val": len(val_df),
            "n_test": len(test_df),
            "n_features": len(data.features),
            **{f"test_{k}": v for k, v in m.items()},
        }
        rows.append(row)

        # Prediction rows
        for i, (_, meta_row) in enumerate(data.meta_test.iterrows()):
            pred_rows.append({
                "test_drug": test_drug,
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


def parse_args():
    parser = argparse.ArgumentParser(description="Leave-One-Drug-Out PK prediction")
    parser.add_argument("--data-path", default=str(DATA_PATH))
    parser.add_argument("--mol-repr", default="graph_gat", choices=MOL_REPR_CHOICES,
                        help="Molecular representation to use")
    parser.add_argument("--encoder", default="resmlp", choices=["mlp", "resmlp"])
    parser.add_argument("--dynamics-mode", default="physics", choices=["physics", "generic", "none"])
    parser.add_argument("--use-film", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-dose-history", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dose-windows", nargs="*", type=float, default=[24.0, 48.0, 72.0, 168.0])
    parser.add_argument("--target", default="target_log_dv", choices=["target_dv", "target_log_dv"])
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--graph-dim", type=int, default=32)
    parser.add_argument("--graph-hidden", type=int, default=16)
    parser.add_argument("--graph-heads", type=int, default=2)
    parser.add_argument("--n-euler-steps", type=int, default=20)
    parser.add_argument("--physics-lambda-init", type=float, default=0.5)
    parser.add_argument("--morgan-bits", type=int, default=1024)
    parser.add_argument("--chemberta-model", default="seyonec/ChemBERTa-zinc-base-v1",
                        help="HuggingFace model name for ChemBERTa mol_repr")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-size", type=float, default=0.2)
    parser.add_argument("--test-drugs", nargs="*", default=None,
                        help="Optional subset of held-out drugs for quick debugging or targeted reruns")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", default=str(OUT_DIR))
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results, predictions = run(args)
    results = results.sort_values(["mol_repr", "test_drug"]).reset_index(drop=True)

    tag = f"{args.mol_repr}_{args.encoder}_seed{args.seed}"
    results.to_csv(out_dir / f"lodo_results_{tag}.csv", index=False)
    predictions.to_csv(out_dir / f"lodo_predictions_{tag}.csv", index=False)

    with open(out_dir / f"lodo_run_config_{tag}.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    print(f"\n[lodo] Results summary (mol_repr={args.mol_repr}):")
    print(results[["test_drug", "mol_repr", "test_rmse", "test_mae", "test_r2"]].to_string(index=False))
    macro = results["test_rmse"].mean()
    print(f"[lodo] Macro RMSE: {macro:.4f}")
    print(f"[lodo] Saved to {out_dir}")


if __name__ == "__main__":
    main()
