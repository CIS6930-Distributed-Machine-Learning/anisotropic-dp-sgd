# Anisotropic Run

This file is for the person running the anisotropic DP-SGD method.

Use the exact commands below so the run is directly comparable to the isotropic
baseline in `docs/BASELINE_RUN.md`.

## Goal

Run CIFAR-10 training with:

- anisotropic noise injection
- a public-data split used to estimate the signal subspace
- the same seed
- the same optimizer and privacy hyperparameters as the baseline

## One-time setup

Run these commands from the repo root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
mkdir -p results
```

The dataset is expected at `data/`. Do not use `--download` unless the dataset
is missing.

## Exact run command

Use `cpu` if you do not have an accelerator. If you are on Apple Silicon, you
can replace `cpu` with `mps`.

```bash
source .venv/bin/activate
PYTHONPATH=. python experiments/train_cifar.py \
  --dataset cifar10 \
  --data-root data \
  --model resnet18 \
  --epochs 5 \
  --batch-size 16 \
  --eval-batch-size 128 \
  --physical-batch-size 4 \
  --learning-rate 0.05 \
  --weight-decay 0.0 \
  --momentum 0.9 \
  --max-grad-norm 1.0 \
  --noise-multiplier 1.0 \
  --delta 1e-5 \
  --alphas 4.0 \
  --public-fraction 0.1 \
  --public-subspace-rank 4 \
  --public-subspace-batches 4 \
  --public-pretrain-epochs 0 \
  --seed 0 \
  --device cpu \
  --num-workers 0 \
  --output-json results/anisotropic_cifar10_resnet18_alpha4.json
```

## What to send back

After the run finishes, share:

- `results/anisotropic_cifar10_resnet18_alpha4.json`
- the terminal output showing final `epsilon`, `test_accuracy`, and `test_loss`

## Important note

Do not change any hyperparameters if the goal is a fair comparison with the
baseline. The only intended differences are:

- `--alphas 4.0`
- `--public-subspace-rank 4`
- `--public-subspace-batches 4`
