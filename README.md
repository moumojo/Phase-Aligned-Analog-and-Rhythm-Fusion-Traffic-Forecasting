# Phase-Aligned Analog and Rhythm Fusion (PARF)

Code and compact trained checkpoints for **Borrow the Past, Fit the Present: Phase-Aligned Analog and Rhythm Fusion for Cross-Mode Traffic Forecasting**.

PARF combines same-phase historical increments, shared Fourier rhythm prototypes, latent-route interaction, and a gated readout with residual correction. The main model has 327,222 parameters (0.33M) and does not use a language model or require GPT-2 downloads.

## Install

Python 3.10 or newer is recommended. Install the PyTorch build appropriate for your CPU/CUDA environment, then install the remaining requirements:

```bash
pip install -r requirements.txt
```

## Data

Download the processed traffic arrays separately from the [LLM-UTP data release](https://github.com/LLM-UTP/LLM-UTP). Place the eight Stage 2 arrays under `data/stage2/`, or point `PARF_DATA_ROOT` to their directory. The filenames are `bjfine-tuning.npy`, `shfine-tuning.npy`, `hzfine-tuning.npy`, `03fine-tuning.npy`, `04fine-tunning.npy`, `08fine-tuning.npy`, `bikefine-tuning.npy`, and `taxifine-tuning.npy`. Arrays have shape `[nodes, time, channels]`; channel 0 contains flow. Data, dependency installers, upstream GPT-2 weights, caches and optimizer snapshots are excluded.

To reuse an existing data directory (PowerShell):

```powershell
$env:PARF_DATA_ROOT = "D:/traffic-data"
```

On Linux/macOS:

```bash
export PARF_DATA_ROOT=/path/to/traffic-data
```

## Evaluate supplied checkpoints

Run commands from this repository folder. CPU is used when CUDA is unavailable.
Set `PARF_DEVICE=cpu` to force CPU evaluation, or `PARF_DEVICE=cuda:0` to select a GPU.

```bash
# S1: joint training followed by target fine-tuning
python run.py predict --dataset bj --checkpoint checkpoints/S1/seed2026/bj/best_model.pth

# S2: joint model, evaluated directly without target fine-tuning
python run.py predict --dataset all --checkpoint checkpoints/S2/seed2026/joint/best_model.pth

# S3: an independently trained model for one dataset
python run.py predict --dataset hz --checkpoint checkpoints/S3/seed2026/hz/best_model.pth
```

S1 weights are supplied for all eight datasets at seeds 2026, 2027 and 2028. Three joint checkpoints and eight S3 checkpoints are also included: 35 best-model files in total. The `checkpoints/` directory contains only `.pth` weights. Evaluation writes metrics under `outputs/evaluation/`.

Report the mean of separately evaluated seed metrics when comparing with the paper's S1 mean. Passing several checkpoints to `--checkpoint` averages their predictions instead and is an ensemble, a different quantity.

## Train

Defaults match the main compact architecture: temporal retrieval only, seven cycles, width 128, two route blocks, 32 prototypes, eight harmonics, 120 epochs and patience 15. Training artifacts go to the ignored `save_model/` directory. Full settings are saved in each run's config.

```bash
# Joint training: this checkpoint is also the S2 model
python run.py stage1 --stage1-datasets all --tag joint --seed 2026

# S1: replace the path with the checkpoint printed by stage1
python run.py stage2 --dataset all --stage1 save_model/YOUR_JOINT_RUN/best_model.pth --tag s1 --seed 2026

# S3: train only one dataset from scratch using its Stage 1 split
python run.py stage1 --stage1-datasets bj --tag s3_bj --seed 2026
```

The Stage 2 command scales the initial learning rate by 0.3, giving 0.0003 from the default 0.001. The `configs/main.json` file summarizes settings.

## Component variants

Training switches include `--no-analogs`, `--no-prototypes`, `--no-transport` (latent routes), and `--no-level-shift`. S1 component experiments apply a switch during both joint training and fine-tuning. Component-ablation and experimental variant weights are omitted; the full-model checkpoints and code are retained.

The historical internal class/entry names `PATModel`, `PATLLM`, and `pat_run.py` remain to preserve compatibility. `from model import PARF` exposes the main model with its paper name.

## Optional language-model branch

Install `requirements-llm.txt` and use `--llm` to train PARF-LLM. It downloads `openai-community/gpt2` through Transformers, or reads a local model specified by `PARF_GPT2`. `--llm-random-init` initializes the same architecture without pretrained language weights. Optional trained LLM checkpoints are not bundled; the main compact model and its supplied weights require none of these files.

## Verification

```bash
python scripts/check_release.py
```

This loads every bundled checkpoint with strict state matching and runs a synthetic main-model forward/backward check without downloading data. Benchmark evaluation still needs the processed arrays. See [THIRD_PARTY.md](THIRD_PARTY.md) for upstream attribution and licensing notes.
