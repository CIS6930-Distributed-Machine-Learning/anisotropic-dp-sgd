# Baseline Utility Run

This file is for the person running the isotropic DP-SGD baseline when the goal
is practical utility rather than reproducing the original low-batch comparison.

## Goal

Run a stronger CIFAR-10 isotropic baseline with:

- the same utility-oriented model and optimizer setup as the anisotropic run,
- a much larger logical batch size to improve signal-to-noise ratio,
- the same public-data split and public pretraining schedule,
- isotropic noise only.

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

## Recommended run command

Use `cpu` if you do not have an accelerator. If you are on Apple Silicon, you
can replace `cpu` with `mps`.

```bash
source .venv/bin/activate
PYTHONPATH=. python experiments/train_cifar.py \
  --dataset cifar10 \
  --data-root data \
  --model small_cnn \
  --epochs 10 \
  --batch-size 512 \
  --eval-batch-size 256 \
  --physical-batch-size 16 \
  --learning-rate 0.5 \
  --weight-decay 0.0 \
  --momentum 0.9 \
  --max-grad-norm 1.0 \
  --noise-multiplier 1.0 \
  --delta 1e-5 \
  --alphas 0.0 \
  --public-fraction 0.1 \
  --public-subspace-rank 0 \
  --public-subspace-batches 0 \
  --public-subspace-center centered \
  --public-pretrain-epochs 5 \
  --public-pretrain-learning-rate 0.05 \
  --seed 0 \
  --device cpu \
  --num-workers 0 \
  --output-json results/baseline_cifar10_smallcnn_utility.json
```

## Why this is the right baseline

- `small_cnn` and `batch-size 512` match the utility-oriented anisotropic run,
  so the comparison is no longer dominated by the original tiny-batch,
  high-noise regime.
- `public-pretrain-epochs 5` matches the anisotropic run so both models get the
  same non-private warm start.
- `--alphas 0.0` keeps the noise isotropic.
- `--public-subspace-rank 0` and `--public-subspace-batches 0` disable the
  anisotropic subspace mechanism entirely.

## What to send back

After the run finishes, share:

- `results/baseline_cifar10_smallcnn_utility.json`
- the terminal output showing final `epsilon`, `test_accuracy`, and `test_loss`

## Multi-Seed Baseline Sweep

When you want the baseline side of a defensible comparison, run:

```bash
source .venv/bin/activate
for seed in 0 1 2 3 4; do
  PYTHONPATH=. python experiments/train_cifar.py \
    --dataset cifar10 \
    --data-root data \
    --model small_cnn \
    --epochs 10 \
    --batch-size 512 \
    --eval-batch-size 256 \
    --physical-batch-size 16 \
    --learning-rate 0.5 \
    --weight-decay 0.0 \
    --momentum 0.9 \
    --max-grad-norm 1.0 \
    --noise-multiplier 1.0 \
    --delta 1e-5 \
    --alphas 0.0 \
    --public-fraction 0.1 \
    --public-subspace-rank 0 \
    --public-subspace-batches 0 \
    --public-subspace-center centered \
    --public-pretrain-epochs 5 \
    --public-pretrain-learning-rate 0.05 \
    --seed "${seed}" \
    --device cpu \
    --num-workers 0 \
    --output-json "results/baseline_cifar10_smallcnn_utility_seed${seed}.json"
done
```

## Important note

If you want a fair isotropic-vs-anisotropic utility comparison, keep everything
the same between this file and
[ANISOTROPIC_RUN.md](/Users/jatin.salve/Desktop/FL/code/anisotropic-dp-sgd/docs/ANISOTROPIC_RUN.md)
for the shared settings:

- model and optimizer settings,
- public split and public pretraining,
- privacy budget,
- number of epochs,
- evaluation setup.

Then treat the anisotropic-only controls in the other file as the thing under
test.
