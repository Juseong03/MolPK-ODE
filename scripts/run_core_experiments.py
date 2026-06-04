#!/usr/bin/env python3
"""Run the retained PK/PD benchmark experiments from one entry point."""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable
RUN_LOG_DIR: Path | None = None
RUN_COUNTER = 0

LODO_REPRS = ["no_mol", "morgan_fp", "graph_gcn", "graph_gat", "chemberta", "unimol"]
ABLATIONS = {
    "full": [],
    "no_dose_hist": ["--no-include-dose-history"],
    "dynamics_none": ["--dynamics-mode", "none"],
    "dynamics_generic": ["--dynamics-mode", "generic"],
    "no_mol": ["--molecular-mode", "no_mol_only"],
    "no_indicators": ["--no-include-dataset-indicator"],
}


def configure_logs(args: argparse.Namespace) -> None:
    global RUN_LOG_DIR
    if args.dry_run or args.no_log:
        RUN_LOG_DIR = None
        return
    if args.log_dir:
        RUN_LOG_DIR = Path(args.log_dir)
        if not RUN_LOG_DIR.is_absolute():
            RUN_LOG_DIR = PROJECT_ROOT / RUN_LOG_DIR
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        RUN_LOG_DIR = PROJECT_ROOT / "logs" / f"{args.command}_{stamp}"
    RUN_LOG_DIR.mkdir(parents=True, exist_ok=True)


def run(cmd: list[str], dry_run: bool, env: dict[str, str] | None = None) -> None:
    global RUN_COUNTER
    printable = " ".join(cmd)
    print(f"\n$ {printable}", flush=True)
    if dry_run:
        return

    run_env = os.environ.copy()
    if env:
        run_env.update(env)

    log_path = None
    if RUN_LOG_DIR is not None:
        RUN_COUNTER += 1
        label = Path(cmd[1]).stem if len(cmd) > 1 else Path(cmd[0]).stem
        log_path = RUN_LOG_DIR / f"{RUN_COUNTER:03d}_{label}.log"
        with (RUN_LOG_DIR / "commands.txt").open("a", encoding="utf-8") as f:
            f.write(f"[{RUN_COUNTER:03d}] {printable}\n")
        print(f"[log] {log_path.relative_to(PROJECT_ROOT)}", flush=True)

    proc = subprocess.Popen(
        cmd,
        cwd=PROJECT_ROOT,
        env=run_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    if proc.stdout is None:
        raise RuntimeError("Failed to capture subprocess output")

    if log_path is None:
        for line in proc.stdout:
            print(line, end="")
    else:
        with log_path.open("w", encoding="utf-8") as f:
            f.write(f"$ {printable}\n\n")
            for line in proc.stdout:
                print(line, end="")
                f.write(line)

    rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)


def move_output(src: Path, dst: Path, dry_run: bool) -> None:
    print(f"  -> {dst.relative_to(PROJECT_ROOT)}", flush=True)
    if dry_run:
        return
    if not src.exists():
        raise FileNotFoundError(f"Expected output not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))


def clean_tmp(path: Path, dry_run: bool) -> None:
    if not dry_run and path.exists():
        shutil.rmtree(path)


def seed_values(args: argparse.Namespace) -> list[int]:
    return [int(s) for s in args.seeds]


def add_common_train_args(cmd: list[str], args: argparse.Namespace) -> list[str]:
    cmd += ["--epochs", str(args.epochs), "--device", args.device]
    if args.batch_size is not None:
        cmd += ["--batch-size", str(args.batch_size)]
    return cmd


def run_lodo(args: argparse.Namespace) -> None:
    reps = args.reprs or LODO_REPRS
    for seed in seed_values(args):
        for repr_name in reps:
            cmd = [PYTHON, "experiments/run_lodo_benchmark.py", "--mol-repr", repr_name, "--seed", str(seed)]
            if args.save_predictions:
                pass  # run_lodo_benchmark always writes prediction files.
            if args.test_drugs:
                cmd += ["--test-drugs", *args.test_drugs]
            run(add_common_train_args(cmd, args), args.dry_run)
    if args.aggregate:
        run([PYTHON, "scripts/aggregate_pk_lodo.py"], args.dry_run)


def run_unipk(args: argparse.Namespace) -> None:
    reps = args.reprs or ["no_mol", "graph_gcn", "graph_gat", "chemberta"]
    for seed in seed_values(args):
        for repr_name in reps:
            cmd = [PYTHON, "experiments/run_unipk_lodo_baseline.py", "--mol-repr", repr_name, "--seed", str(seed)]
            if args.test_drugs:
                cmd += ["--test-drugs", *args.test_drugs]
            run(add_common_train_args(cmd, args), args.dry_run)


def run_fuseode(args: argparse.Namespace) -> None:
    for seed in seed_values(args):
        for graph_encoder in args.graph_encoders:
            out_tag = graph_encoder
            base = PROJECT_ROOT / "results" / f"molpkode_{out_tag}"
            tmp = base / f"tmp_seed{seed}"
            clean_tmp(tmp, args.dry_run)
            cmd = [
                PYTHON,
                "experiments/train_molpkode.py",
                "--tasks", "pk",
                "--target", "target_log_dv",
                "--graph-encoder", graph_encoder,
                "--no-include-drug-indicator",
                "--output-dir", str(tmp),
                "--seed", str(seed),
            ]
            if args.save_predictions:
                cmd += ["--save-predictions"]
            run(add_common_train_args(cmd, args), args.dry_run)
            prefix = f"molpkode_{out_tag}"
            move_output(tmp / "molpkode_results.csv", base / "seed_runs" / f"{prefix}_seed{seed}.csv", args.dry_run)
            if args.save_predictions:
                move_output(tmp / "molpkode_predictions.csv", base / "seed_runs" / f"{prefix}_predictions_seed{seed}.csv", args.dry_run)
            clean_tmp(tmp, args.dry_run)


def run_no_mol(args: argparse.Namespace) -> None:
    base = PROJECT_ROOT / "results" / "no_mol_pk"
    for seed in seed_values(args):
        tmp = base / f"tmp_seed{seed}"
        clean_tmp(tmp, args.dry_run)
        cmd = [
            PYTHON,
            "experiments/train_no_mol_pk.py",
            "--tasks", "pk",
            "--target", "target_log_dv",
            "--no-include-drug-indicator",
            "--output-dir", str(tmp),
            "--seed", str(seed),
        ]
        if args.save_predictions:
            cmd += ["--save-predictions"]
        run(add_common_train_args(cmd, args), args.dry_run)
        move_output(tmp / "no_mol_pk_results.csv", base / "seed_runs" / f"no_mol_pk_seed{seed}.csv", args.dry_run)
        if args.save_predictions:
            move_output(tmp / "no_mol_pk_predictions.csv", base / "seed_runs" / f"no_mol_pk_predictions_seed{seed}.csv", args.dry_run)
        clean_tmp(tmp, args.dry_run)


def run_ablation(args: argparse.Namespace) -> None:
    configs = args.ablation_configs or list(ABLATIONS)
    for seed in seed_values(args):
        for graph_encoder in args.graph_encoders:
            for config in configs:
                out_tag = f"pk_primary_ablation_{config}_{graph_encoder}"
                base = PROJECT_ROOT / "results" / out_tag
                tmp = base / f"tmp_seed{seed}"
                clean_tmp(tmp, args.dry_run)
                cmd = [
                    PYTHON,
                    "experiments/train_molpkode.py",
                    "--tasks", "pk",
                    "--target", "target_log_dv",
                    "--graph-encoder", graph_encoder,
                    "--no-include-drug-indicator",
                    "--output-dir", str(tmp),
                    "--seed", str(seed),
                    *ABLATIONS[config],
                ]
                run(add_common_train_args(cmd, args), args.dry_run)
                move_output(tmp / "molpkode_results.csv", base / "seed_runs" / f"{out_tag}_seed{seed}.csv", args.dry_run)
                clean_tmp(tmp, args.dry_run)
    if args.aggregate:
        run([PYTHON, "scripts/aggregate_pk_primary_ablation.py"], args.dry_run)


def run_aggregate(args: argparse.Namespace) -> None:
    run([PYTHON, "scripts/aggregate_pk_lodo.py"], args.dry_run)
    run([PYTHON, "scripts/aggregate_no_mol_pk.py"], args.dry_run, env={"OUT_TAG": "no_mol_pk"})
    for graph_encoder in args.graph_encoders:
        out_tag = graph_encoder
        run(
            [PYTHON, "scripts/aggregate_molpkode.py"],
            args.dry_run,
            env={"GRAPH_ENCODER": graph_encoder, "OUT_TAG": out_tag},
        )
    run([PYTHON, "scripts/aggregate_pk_primary_ablation.py"], args.dry_run)
    run([PYTHON, "scripts/compare_pk_primary_results.py"], args.dry_run)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run retained PK/PD experiments")
    parser.add_argument("command", choices=["lodo", "unipk", "fuseode", "no-mol", "ablation", "aggregate", "all"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--reprs", nargs="+", choices=LODO_REPRS + ["rdkit_desc", "tanimoto_proto"], default=None)
    parser.add_argument("--graph-encoders", nargs="+", choices=["gat", "gcn"], default=["gat", "gcn"])
    parser.add_argument("--ablation-configs", nargs="+", choices=list(ABLATIONS), default=None)
    parser.add_argument("--test-drugs", nargs="+", default=None)
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument("--no-aggregate", dest="aggregate", action="store_false", default=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--log-dir", default=None, help="Directory for per-job logs; defaults to logs/<command>_<timestamp>")
    parser.add_argument("--no-log", action="store_true", help="Disable per-job log files")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logs(args)
    if args.command == "lodo":
        run_lodo(args)
    elif args.command == "unipk":
        run_unipk(args)
    elif args.command == "fuseode":
        run_fuseode(args)
    elif args.command == "no-mol":
        run_no_mol(args)
    elif args.command == "ablation":
        run_ablation(args)
    elif args.command == "aggregate":
        run_aggregate(args)
    elif args.command == "all":
        run_no_mol(args)
        run_fuseode(args)
        run_lodo(args)
        run_ablation(args)
        run_aggregate(args)


if __name__ == "__main__":
    main()
