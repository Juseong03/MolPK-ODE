# MolPK-ODE: Molecular Graph-Informed Physics-Based ODE for Pharmacokinetic Prediction

A physics-informed deep learning framework that predicts drug concentration-time profiles by combining molecular graph neural networks with a concentration-space ODE, trained jointly across multiple drugs and datasets.

## Overview

MolPK-ODE fuses three sources of information:
- **Molecular structure** (SMILES → GCN/GAT) to predict drug-specific PK parameters (elimination rate *k*e, volume of distribution *V*d)
- **Dose history** (tabular encoder over dosing events)
- **Physics prior** (1st-order elimination ODE: d*C*/d*t* = −*k*e·*C*)

The core component is **MolConcODE**, which integrates in concentration space over `time_since_last_dose` with physically correct initial conditions (*C*₀ = dose / *V*d):

```
dC/dt = λ · (−ke · C)  +  (1−λ) · neural_correction(mol_emb, C, t)
```

where λ is a learned physics-neural balance parameter (~0.5 at convergence).

## Results

### Primary Comparison (8 drug datasets, 5 seeds)

| Model | Macro RMSE |
|---|---|
| MolConcODE-GCN | **0.571 ± 0.091** |
| MolConcODE-GAT | **0.571 ± 0.086** |
| No-mol baseline | 0.800 ± 0.102 |

MolPK-ODE outperforms the no-molecule baseline on **7/8 datasets** (−25.3% average).

### Drug Generalization — LODO (16 held-out drugs, 5 seeds)

| Molecular encoder | Macro RMSE | vs No-mol |
|---|---|---|
| UniMol | 2.720 ± 0.082 | −14.1% |
| **GCN (ours)** | **2.775 ± 0.128** | **−12.3%** |
| ChemBERTa | 2.860 ± 0.185 | −9.7% |
| **GAT (ours)** | **2.909 ± 0.088** | **−8.1%** |
| No-mol | 3.166 ± 0.080 | — |
| Morgan FP | 3.497 ± 0.118 | +10.5% |

GCN achieves −12.3% without any pre-training, outperforming ChemBERTa.

### Ablation (multi-task, resmlp, GAT, 5 seeds)

| Config | Macro RMSE | Δ |
|---|---|---|
| Full model (MolConcODE) | 0.646 | — |
| w/o ODE (MLP only) | 0.644 | +0.002 |
| Generic ODE (no physics prior) | 0.637 | −0.009 |
| w/o Molecular graph | 0.648 | +0.002 |
| w/o Dataset indicators | 0.736 | +0.089 |
| **w/o Dose history** | **1.184** | **+0.538** |

## Installation

```bash
git clone https://github.com/your-username/MolPK-ODE.git
cd MolPK-ODE
pip install -r requirements.txt
```

For Uni-Mol support (optional, LODO benchmark only):
```bash
pip install unimol-tools
```

## Quickstart

```bash
# Full pipeline: primary comparison + ablation + LODO (5 seeds, GAT + GCN)
python scripts/run_core_experiments.py all \
    --seeds 1 2 3 4 5 \
    --graph-encoders gat gcn \
    --device cuda \
    --epochs 100

# Dry-run to preview commands without executing
python scripts/run_core_experiments.py all \
    --seeds 1 --epochs 1 --device cpu --dry-run
```

## Running Individual Experiments

```bash
# MolPK-ODE primary model (GAT + GCN)
python scripts/run_core_experiments.py fuseode \
    --seeds 1 2 3 4 5 --graph-encoders gat gcn --device cuda

# No-molecule tabular baseline
python scripts/run_core_experiments.py no-mol \
    --seeds 1 2 3 4 5 --device cuda

# Ablation study
python scripts/run_core_experiments.py ablation \
    --seeds 1 2 3 4 5 --graph-encoders gat gcn --device cuda

# LODO molecular representation benchmark
python scripts/run_core_experiments.py lodo \
    --seeds 1 2 3 4 5 --device cuda

# Aggregate results from completed runs
python scripts/run_core_experiments.py aggregate
```

## Visualization

```bash
# Generate ke/Vd per-drug plots and concentration-time curves
python scripts/visualize_pk_insights.py --device cuda
# Output: results/pk_visualizations/
```

## Repository Structure

```
MolPK-ODE/
├── experiments/
│   ├── train_molpkode.py        # MolPK-ODE main training (GCN/GAT, ablation flags)
│   ├── train_no_mol_pk.py         # No-molecule tabular baseline
│   └── run_lodo_benchmark.py      # LODO molecular representation benchmark
├── models/
│   ├── ode_utils.py               # MolConcODE, GraphConditionedLatentDynamics
│   └── graph_layers.py            # SimpleGCN, SimpleGAT
├── utils/
│   ├── graph_utils.py             # SMILES → graph conversion
│   └── mol_features.py            # Molecular feature extraction
├── scripts/
│   ├── run_core_experiments.py    # Unified experiment runner
│   ├── aggregate_molpkode.py      # Aggregate primary comparison results
│   ├── aggregate_no_mol_pk.py     # Aggregate no-mol baseline results
│   ├── aggregate_pk_lodo.py       # Aggregate LODO results
│   ├── aggregate_pk_primary_ablation.py
│   ├── visualize_pk_insights.py   # ke/Vd and concentration curve figures
│   └── analysis/                  # Optional post-hoc analysis scripts
├── data/
│   └── model_datasets/pooled/
│       ├── pkpd_pooled_with_mol_optional.csv  # MolPK-ODE primary + ablation
│       ├── pkpd_pooled_no_mol.csv             # No-mol baseline
│       └── pk_primary_smiles_strict.csv       # LODO benchmark
└── requirements.txt
```

## Key Design Choices

| Choice | Reason |
|---|---|
| Concentration-space ODE | Latent-space ODE contributed only +0.0007 RMSE; concentration space makes physics prior meaningful |
| `time_since_last_dose` as integration axis | Correct PK time axis; absolute time is wrong for multi-dose regimens |
| FiLM disabled for physics mode | FiLM also conditions on mol_emb → double conditioning with MolConcODE causes interference |
| Drug indicator removed | Label leakage: one-hot drug ID directly encodes the target |
| ciprofloxacin excluded | `target_type=PK_log_transformed`: bacterial count (CFU/mL) PD data, incompatible with PK model |
| Multi-task PK+PD backbone | Outperforms independent and cascade modes |

## Ablation Flags

```bash
python experiments/train_molpkode.py \
    --dynamics-mode physics   # or: generic, none
    --no-use-film             # disable FiLM conditioning
    --no-include-dose-history # ablate dose history
    --molecular-mode no_mol_only  # ablate molecular graph
    --no-include-dataset-indicator  # ablate dataset indicators
```

## Citation

```bibtex
@article{molpkode2026,
  title   = {MolPK-ODE: Molecular Graph-Informed Physics-Based ODE for Pharmacokinetic Prediction},
  author  = {},
  journal = {},
  year    = {2026}
}
```
