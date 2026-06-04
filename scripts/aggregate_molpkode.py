#!/usr/bin/env python3
from __future__ import annotations

import os
import re
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
GRAPH_ENCODER = os.environ.get("GRAPH_ENCODER", "gat")
OUT_TAG = os.environ.get("OUT_TAG", GRAPH_ENCODER)
OUT_DIR = PROJECT_ROOT / "results" / f"molpkode_{OUT_TAG}"
RUN_DIR = OUT_DIR / "seed_runs"
PREFIX = f"molpkode_{OUT_TAG}"


def seed_from_path(path: Path) -> int:
    match = re.search(r"seed(\d+)\.csv$", path.name)
    if not match:
        raise ValueError(f"Cannot parse seed from {path}")
    return int(match.group(1))


def main() -> None:
    paths = sorted(RUN_DIR.glob(f"{PREFIX}_seed*.csv"))
    if not paths:
        raise FileNotFoundError(f"No seed CSV files found under {RUN_DIR}")

    frames = []
    for path in paths:
        df = pd.read_csv(path)
        df["seed"] = seed_from_path(path)
        frames.append(df)

    all_rows = pd.concat(frames, ignore_index=True, sort=False)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_rows.to_csv(OUT_DIR / f"{PREFIX}_all_seeds.csv", index=False)

    best = (
        all_rows.sort_values(["seed", "dataset", "task", "test_rmse"])
        .groupby(["seed", "dataset", "task"], as_index=False)
        .first()
    )
    best.to_csv(OUT_DIR / f"{PREFIX}_best_by_seed.csv", index=False)

    summary = (
        best.groupby(["dataset", "task"])
        .agg(
            best_mode_mode=("mode", lambda s: s.mode().iat[0]),
            best_encoder_mode=("encoder", lambda s: s.mode().iat[0]),
            mol_representation_mode=("mol_representation", lambda s: s.mode().iat[0]),
            graph_encoder_mode=("graph_encoder", lambda s: s.mode().iat[0]),
            graph_dim_mode=("graph_dim", lambda s: s.mode().iat[0]),
            dynamics_model_mode=("dynamics_model", lambda s: s.mode().iat[0]),
            n_euler_steps_mode=("n_euler_steps", lambda s: s.mode().iat[0]),
            physics_lambda_mean=("physics_lambda", "mean"),
            physics_lambda_std=("physics_lambda", "std"),
            n_seeds=("seed", "nunique"),
            test_rmse_mean=("test_rmse", "mean"),
            test_rmse_std=("test_rmse", "std"),
            test_mae_mean=("test_mae", "mean"),
            test_mae_std=("test_mae", "std"),
            test_r2_mean=("test_r2", "mean"),
            test_r2_std=("test_r2", "std"),
            epochs_trained_mean=("epochs_trained", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(OUT_DIR / f"{PREFIX}_best_summary_mean_std.csv", index=False)

    combo_summary = (
        all_rows.groupby(["dataset", "task", "mode", "encoder", "mol_representation", "graph_encoder", "graph_dim", "dynamics_model", "n_euler_steps"])
        .agg(
            n_seeds=("seed", "nunique"),
            physics_lambda_mean=("physics_lambda", "mean"),
            test_rmse_mean=("test_rmse", "mean"),
            test_rmse_std=("test_rmse", "std"),
            test_mae_mean=("test_mae", "mean"),
            test_mae_std=("test_mae", "std"),
            test_r2_mean=("test_r2", "mean"),
            test_r2_std=("test_r2", "std"),
        )
        .reset_index()
        .sort_values(["dataset", "task", "test_rmse_mean"])
    )
    combo_summary.to_csv(OUT_DIR / f"{PREFIX}_combo_summary_mean_std.csv", index=False)

    print("Wrote:")
    for name in [
        f"{PREFIX}_all_seeds.csv",
        f"{PREFIX}_best_by_seed.csv",
        f"{PREFIX}_best_summary_mean_std.csv",
        f"{PREFIX}_combo_summary_mean_std.csv",
    ]:
        print(f"  {OUT_DIR / name}")

    for task in ["pk", "pd"]:
        part = summary[summary["task"].eq(task)]
        if not part.empty:
            print(f"\nTASK {task.upper()} - FUSEODE {GRAPH_ENCODER.upper()} GRAPH/NO_MOL PHYSICS ODE + DOSE HISTORY LOG")
            print(part.to_string(index=False))


if __name__ == "__main__":
    main()
