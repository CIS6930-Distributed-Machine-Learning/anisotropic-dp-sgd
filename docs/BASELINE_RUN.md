# Baseline Run

This file is for the person running the isotropic DP-SGD baseline.

Use the exact commands below so the baseline is directly comparable to the
anisotropic run in `docs/ANISOTROPIC_RUN.md`.

## Goal

Run CIFAR-10 training with:

- isotropic noise only
- the same train/public split as the anisotropic run
- the same seed
- the same optimizer and privacy hyperparameters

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
  --alphas 0.0 \
  --public-fraction 0.1 \
  --public-subspace-rank 0 \
  --public-subspace-batches 0 \
  --public-pretrain-epochs 0 \
  --seed 0 \
  --device cpu \
  --num-workers 0 \
  --output-json results/baseline_cifar10_resnet18.json
```

## What to send back

After the run finishes, share:

- `results/baseline_cifar10_resnet18.json`
- the terminal output showing final `epsilon`, `test_accuracy`, and `test_loss`

## Important note

Keep all settings exactly the same as the anisotropic run except for:

- `--alphas 0.0`
- `--public-subspace-rank 0`
- `--public-subspace-batches 0`

This keeps the comparison clean.
