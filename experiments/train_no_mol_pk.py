from __future__ import annotations

import argparse
import json
import math
import random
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


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "model_datasets" / "pooled" / "pkpd_pooled_no_mol.csv"
OUT_DIR = PROJECT_ROOT / "results" / "no_mol_pk"

ID_COLS = {
    "observation_id", "dataset", "drug", "source_path", "row_in_source",
    "subject_id", "global_subject_id", "target_source_column", "time_unit",
    "target_type", "study", "analyte", "split_group", "split_recommendation",
}
TARGET_COLS = {"target_dv", "target_log_dv", "has_target", "target_scaled"}
TASK_TO_ID = {"pk": 0, "pd": 1}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def normalize_task(value: str) -> str | None:
    text = str(value).lower()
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


def select_features(df: pd.DataFrame) -> list[str]:
    blocked = ID_COLS | TARGET_COLS | {"task_label", "task_id", "scale_group"}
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


class RegressionModel(nn.Module):
    def __init__(self, encoder_name: str, in_dim: int, args):
        super().__init__()
        self.encoder = build_encoder(encoder_name, in_dim, args)
        self.head = nn.Linear(self.encoder.out_dim, 1)

    def forward(self, x):
        return self.head(self.encoder(x)).squeeze(-1)


class MultiTaskModel(nn.Module):
    def __init__(self, encoder_name: str, in_dim: int, args):
        super().__init__()
        self.encoder = build_encoder(encoder_name, in_dim, args)
        self.heads = nn.ModuleDict({"pk": nn.Linear(self.encoder.out_dim, 1), "pd": nn.Linear(self.encoder.out_dim, 1)})

    def forward(self, x, task_id):
        z = self.encoder(x)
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
    x_val: torch.Tensor
    y_val: torch.Tensor
    t_val: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor
    t_test: torch.Tensor
    meta_train: pd.DataFrame
    meta_val: pd.DataFrame
    meta_test: pd.DataFrame
    scaler_x: StandardScaler
    target_stats: dict[str, tuple[float, float]]
    global_target_stats: tuple[float, float]
    features: list[str]
    target_scaling: str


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
    sx = StandardScaler()

    extra_cols = [c for c in ("global_subject_id", "split_group", "time") if c in df.columns]
    meta_cols = ["dataset", "drug", "task_label", "scale_group", target] + extra_cols
    return Prepared(
        torch.tensor(sx.fit_transform(x[train_idx]), dtype=torch.float32),
        torch.tensor(y_scaled[train_idx], dtype=torch.float32),
        torch.tensor(t[train_idx], dtype=torch.long),
        torch.tensor(sx.transform(x[val_idx]), dtype=torch.float32),
        torch.tensor(y_scaled[val_idx], dtype=torch.float32),
        torch.tensor(t[val_idx], dtype=torch.long),
        torch.tensor(sx.transform(x[test_idx]), dtype=torch.float32),
        torch.tensor(y_scaled[test_idx], dtype=torch.float32),
        torch.tensor(t[test_idx], dtype=torch.long),
        df.iloc[train_idx][meta_cols].reset_index(drop=True),
        df.iloc[val_idx][meta_cols].reset_index(drop=True),
        df.iloc[test_idx][meta_cols].reset_index(drop=True),
        sx,
        target_stats,
        global_stats,
        features,
        args.target_scaling,
    )


def evaluate(model, data: Prepared, split: str, device, multitask: bool):
    x = getattr(data, f"x_{split}")
    y = getattr(data, f"y_{split}")
    t = getattr(data, f"t_{split}")
    meta = getattr(data, f"meta_{split}")
    model.eval()
    with torch.no_grad():
        if multitask:
            pred_scaled = model(x.to(device), t.to(device)).cpu().numpy()
        else:
            pred_scaled = model(x.to(device)).cpu().numpy()
    pred = inverse_target(pred_scaled, meta, data.target_stats, data.global_target_stats)
    true = inverse_target(y.cpu().numpy(), meta, data.target_stats, data.global_target_stats)
    return true, pred, t.cpu().numpy(), meta


def train(df: pd.DataFrame, args, encoder: str, target: str, multitask: bool):
    data = prepare(df, args, target)
    device = torch.device(args.device)
    model = MultiTaskModel(encoder, len(data.features), args) if multitask else RegressionModel(encoder, len(data.features), args)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loader = DataLoader(
        TensorDataset(data.x_train, data.y_train, data.t_train),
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
        for xb, yb, tb in loader:
            xb, yb, tb = xb.to(device), yb.to(device), tb.to(device)
            opt.zero_grad()
            pred = model(xb, tb) if multitask else model(xb)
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


def metric_rows(mode: str, encoder: str, target: str, model, data: Prepared, history, device, multitask: bool):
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
                "target_scaling": data.target_scaling,
                **{f"val_{k}": v for k, v in val.items()},
                **{f"test_{k}": v for k, v in test.items()},
            })
    return rows


def prediction_rows(mode: str, encoder: str, target: str, model, data: Prepared, device, multitask: bool) -> list[dict]:
    true_test, pred_test, _, meta_test = evaluate(model, data, "test", device, multitask)
    rows = []
    for i, (_, row) in enumerate(meta_test.iterrows()):
        rows.append({
            "mode": mode,
            "encoder": encoder,
            "split": "test",
            "dataset": row.get("dataset"),
            "drug": row.get("drug"),
            "task": row.get("task_label"),
            "global_subject_id": row.get("global_subject_id"),
            "split_group": row.get("split_group"),
            "time": row.get("time"),
            "y_true": float(true_test[i]),
            "y_pred": float(pred_test[i]),
            "residual": float(pred_test[i] - true_test[i]),
            "abs_error": float(abs(pred_test[i] - true_test[i])),
            "squared_error": float((pred_test[i] - true_test[i]) ** 2),
            "target_scaling": data.target_scaling,
        })
    return rows


def add_pk_context(df: pd.DataFrame, pk_model, pk_data: Prepared, args) -> pd.DataFrame:
    features = pk_data.features
    x = df.reindex(columns=features).replace([np.inf, -np.inf], np.nan).fillna(0.0).astype("float32").to_numpy()
    x_scaled = pk_data.scaler_x.transform(x)
    with torch.no_grad():
        pred_scaled = pk_model(torch.tensor(x_scaled, dtype=torch.float32).to(args.device)).cpu().numpy()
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
                rows.extend(metric_rows("independent", encoder, args.target, model, data, history, device, False))
                if args.save_predictions:
                    pred_rows.extend(prediction_rows("independent", encoder, args.target, model, data, device, False))

        if "multi_task" in args.modes and len(raw) >= args.min_rows:
            model, data, history = train(raw, args, encoder, args.target, multitask=True)
            rows.extend(metric_rows("multi_task", encoder, args.target, model, data, history, device, True))
            if args.save_predictions:
                pred_rows.extend(prediction_rows("multi_task", encoder, args.target, model, data, device, True))

        if "cascade" in args.modes:
            pk = raw[raw["task_label"] == "pk"].copy()
            pd_part = raw[raw["task_label"] == "pd"].copy()
            if len(pk) >= args.min_rows:
                pk_model, pk_data, pk_history = train(pk, args, encoder, args.target, multitask=False)
                rows.extend(metric_rows("cascade", encoder, args.target, pk_model, pk_data, pk_history, device, False))
                if args.save_predictions:
                    pred_rows.extend(prediction_rows("cascade", encoder, args.target, pk_model, pk_data, device, False))
                if len(pd_part) >= args.min_rows:
                    pd_with_context = add_pk_context(pd_part, pk_model, pk_data, args)
                    pd_model, pd_data, pd_history = train(pd_with_context, args, encoder, args.target, multitask=False)
                    rows.extend(metric_rows("cascade", encoder, args.target, pd_model, pd_data, pd_history, device, False))
                    if args.save_predictions:
                        pred_rows.extend(prediction_rows("cascade", encoder, args.target, pd_model, pd_data, device, False))
    pred_df = pd.DataFrame(pred_rows) if args.save_predictions else None
    return pd.DataFrame(rows), pred_df


def parse_args():
    parser = argparse.ArgumentParser(description="Pooled no-molecule PK baseline")
    parser.add_argument("--data-path", default=str(DATA_PATH))
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--modes", nargs="*", default=["independent", "multi_task", "cascade"], choices=["independent", "multi_task", "cascade"])
    parser.add_argument("--encoders", nargs="*", default=["mlp", "resmlp", "cnn", "lstm", "gru", "transformer", "moe"], choices=["mlp", "resmlp", "cnn", "lstm", "gru", "transformer", "moe"])
    parser.add_argument("--tasks", nargs="*", default=["pk", "pd"], choices=["pk", "pd"])
    parser.add_argument("--target", default="target_dv", choices=["target_dv", "target_log_dv"])
    parser.add_argument("--target-scaling", default="dataset_task", choices=["global", "dataset", "dataset_task"])
    parser.add_argument("--include-dataset-indicator", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-drug-indicator", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--num-experts", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--val-size", type=float, default=0.2)
    parser.add_argument("--train-fraction", type=float, default=1.0,
                        help="Fraction of train groups to keep for sample-efficiency experiments.")
    parser.add_argument("--min-rows", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", default=str(OUT_DIR))
    parser.add_argument("--save-predictions", action=argparse.BooleanOptionalAction, default=False)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results, predictions = run(args)
    results = results.sort_values(["dataset", "task", "mode", "test_rmse"]).reset_index(drop=True)
    results.to_csv(out_dir / "no_mol_pk_results.csv", index=False)
    with open(out_dir / "run_config.json", "w") as f:
        json.dump(vars(args), f, indent=2)
    if predictions is not None:
        predictions.to_csv(out_dir / "no_mol_pk_predictions.csv", index=False)
        print(f"Saved predictions: {out_dir / 'no_mol_pk_predictions.csv'}")
    print(results.to_string(index=False))
    print(f"Saved: {out_dir / 'no_mol_pk_results.csv'}")


if __name__ == "__main__":
    main()
