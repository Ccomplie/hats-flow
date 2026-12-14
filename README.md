# HATS-Flow

Official implementation of **HATS-Flow** (*History-Adaptive Trajectory Sources and Conditional Flow Refinement*) for multivariate probabilistic time-series forecasting.

## Repository Structure

```text
hats-flow/
├── configs/                 # Main-table dataset configurations (8 benchmarks)
├── data/
│   ├── datasets.py          # Chronological CSV and audited benchmark window loaders
│   └── timefeatures.py      # Calendar time-feature encoders
├── datasets/                # Place downloaded public datasets here (see below)
├── models/
│   ├── hats_flow.py         # Full two-stage HATS-Flow model & cached ODE sampler
│   ├── source.py            # Decomposition-driven low-rank factor Gaussian source
│   └── velocity_field.py    # Conditional Transformer velocity network (per-variate history + ELU+1 linear cross-variate attention + EMA)
├── evaluate.py              # Full-test evaluation (source, Euler-16, and AB2-8)
├── metrics.py               # CRPS, QICE, CRPS-sum, Energy Score, Variogram Score, etc.
├── train.py                 # Two-stage training (Stage 1: source, Stage 2: EMA flow matching)
├── run_main_table.sh        # One-click reproduction script for all 8 datasets x 3 seeds
└── requirements.txt
```

## Environment Setup

Python 3.10+ with PyTorch (CUDA recommended) is required. Install dependencies with:

```bash
pip install -r requirements.txt
```

## Datasets

All eight benchmark datasets are publicly available. Dataset files are not bundled in this repository; please download the prepared dataset archive from the link below and extract it into `datasets/`:

- **Dataset Download Link (Cloud Drive)**: [Datasets]<https://drive.google.com/drive/folders/1WwJPs3rvBQe4N4Z1q4i7iLznaL3ZXg-H?usp=sharing>

Expected directory layout under `datasets/`:

```text
datasets/
├── exchange_rate/
│   └── exchange_rate.csv
├── illness/
│   └── national_illness.csv
├── electricity/
│   └── electricity.csv
├── solar/
│   └── solar.csv
├── PEMS/
│   ├── PEMS04.npz
│   └── PEMS08.npz
├── taxi_30min/
│   ├── train/*.json
│   └── test/*.json
└── wiki2000_nips/
    ├── train/*.json
    └── test/*.json
```

## Reproduction Configuration

A single unified architecture and flow-matching setup is shared identically across all eight benchmark datasets.

### Shared Model & Optimization Settings

| Component | Parameter | Value |
| :--- | :--- | :--- |
| Trajectory Source (`DLinearSource`) | Moving-average kernel size $k$ | `25` |
| | Factor rank $R$ | `4` |
| | Two-layer GELU factor head hidden width $m$ | `64` |
| | Local std bounds $[\sigma_{\min}, \sigma_{\max}]$ | `[0.05, 5.0]` |
| | History normalization std floor | `0.01` |
| | Stage-1 training objective | Decoupled source NLL (exact joint NLL for validation) |
| Velocity Field (`VelocityField`) | Model dimension `d_model` | `192` |
| | Transformer blocks `n_layers` | `4` |
| | Attention heads `n_heads` (`head_dim`) | `6` (`32`) |
| | Feed-forward width `d_ff` | `512` |
| | Dropout | `0.05` |
| | Forecast / history patch length | `12` / `12` |
| | History conditioning | Per-variate patched history + zero-init direct history residual (`DirectHistMLP`) + per-variate cross-attention |
| | Cross-variate attention | $O(C \cdot d_h^2)$ `ELU+1` kernel linear attention |
| | Conditioning modulation | Broadcast-first AdaLN-Zero (4 sublayers per block) |
| Flow Matching & Sampling | Path smoothing noise $\sigma$ | `0.08` (all 8 datasets) |
| | EMA decay | `0.999` (used for validation and inference) |
| | ODE solvers | Explicit Euler (`NFE = 16`) and 2nd-order Adams-Bashforth `AB2` (`NFE = 8`) with origin-level static/KV caching |
| Training Schedule | Stage 1 (source) | `30` epochs, AdamW (`lr = 5e-4`, `weight_decay = 1e-4`), cosine decay to `5%` |
| | Stage 2 (flow; source frozen) | AdamW (`lr = 6e-4`, `weight_decay = 1e-4`), cosine decay to `5%`, EMA `0.999`, early stopping on validation CFM loss |
| | Gradient clipping | Max norm `1.0` |
| Evaluation | Forecast trajectories per test origin | `S = 100` |
| | Random seeds | `1, 2, 3` (flow stage offset `+20000`, val offset `+10000`, test offset `+100000`) |

### Dataset-Specific Protocol & Runtime Settings

| Dataset | Variates ($C$) | Lookback ($S$) | Horizon ($P$) | Split Protocol | Train Batch | Eval Batch | Sample Chunk | Stage-2 Epochs / Patience |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| Exchange | 8 | 168 | 192 | 70 / 10 / 20 | 32 | 32 | 25 | 130 / 18 |
| ILI | 7 | 168 | 36 | 70 / 10 / 20 | 32 | 32 | 25 | 130 / 18 |
| ECL | 321 | 168 | 192 | 70 / 10 / 20 | 8 | 4 | 25 | 70 / 14 |
| Solar | 137 | 168 | 192 | 70 / 10 / 20 | 16 | 4 | 25 | 65 / 14 |
| PEMS04 | 307 | 96 | 12 | 60 / 20 / 20 | 64 | 32 | 25 | 120 / 16 |
| PEMS08 | 170 | 96 | 12 | 60 / 20 / 20 | 64 | 32 | 25 | 120 / 16 |
| Taxi | 1214 | 48 | 24 | Rolling (56 test origins) | 8 | 8 | 20 | 130 / 18 |
| Wikipedia | 2000 | 90 | 30 | Rolling (5 test origins) | 4 | 1 | 10 | 130 / 18 |

## Usage

### Run a Single Dataset and Seed

```bash
python train.py --config configs/pems04.yaml --seed 1
python evaluate.py --run-dir outputs/pems04_s1
```

Outputs are written to `outputs/<dataset>_s<seed>/`:
- `resolved_config.yaml`: exact resolved hyperparameters
- `source_best.pt`: best Stage-1 source checkpoint
- `best.pt`: best Stage-2 HATS-Flow checkpoint (EMA weights)
- `training_summary.json`: training runtime, parameter count, and peak GPU memory
- `metrics.json`: test-set metrics for `source` (Stage 1 alone), `hats_flow_euler` (Euler-16), and `hats_flow_ab2` (AB2-8)

### Reproduce the Full Main Tables

```bash
bash run_main_table.sh
```

## Evaluation Metrics

`evaluate.py` reports all main-table metrics in `metrics.json`:
- **`crps`**: Train-standardized marginal empirical CRPS ($S = 100$).
- **`qice_x100`**: Quantile Interval Coverage Error ($\times 100$, $K = 10$ bins).
- **`energy_score`**: Joint $P \times C$ Energy Score in train-standardized coordinates.
- **`crps_sum`** (Exchange, ILI, ECL, Solar): Normalized CRPS of the cross-variable sum in train-standardized coordinates.
- **`benchmark_crps_sum`** (PEMS04, PEMS08, Taxi, Wikipedia): GluonTS-style normalized CRPS-sum on the original data scale (19 quantiles `0.05:0.05:0.95`).
