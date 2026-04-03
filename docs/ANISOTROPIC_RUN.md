# Anisotropic Utility Run

This file is for the person running the anisotropic DP-SGD method when the
goal is practical utility rather than a strict apples-to-apples comparison with
the original baseline.

## Goal

Run a stronger CIFAR-10 configuration with:

- a smaller model that is easier to optimize under DP noise,
- a much larger logical batch size to improve signal-to-noise ratio,
- public pretraining over the full public split,
- an uncentered public subspace so the dominant mean gradient direction is not
  removed before SVD,
- a smaller anisotropy strength than the original `alpha=4.0` trial.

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
  --alphas 0.5 \
  --public-fraction 0.1 \
  --public-subspace-rank 8 \
  --public-subspace-batches 64 \
  --public-subspace-center uncentered \
  --public-pretrain-epochs 5 \
  --public-pretrain-learning-rate 0.05 \
  --seed 0 \
  --device cpu \
  --num-workers 0 \
  --output-json results/anisotropic_cifar10_smallcnn_alpha0p5_utility.json
```

## Why this should work better

- `small_cnn` keeps the parameter dimension far lower than `resnet18`, which
  makes isotropic and anisotropic DP noise less overwhelming.
- `batch-size 512` improves the update SNR without increasing memory pressure,
  because per-sample gradients are still computed in microbatches of
  `physical-batch-size 16`.
- `public-pretrain-epochs 5` now uses the full public loader instead of being
  implicitly capped by `public-subspace-batches`.
- `public-subspace-center uncentered` keeps the dominant public gradient
  direction available to the anisotropic mechanism.
- `alpha=0.5` is a safer first utility run than the original `alpha=4.0`.

## Optional follow-up sweep

If the run is stable, try one of these next:

- keep everything the same and change `--alphas 1.0`
- keep everything the same and change `--public-subspace-rank 16`
- keep everything the same and change `--public-subspace-batches 128`

Change only one knob at a time so the comparison stays interpretable.

## What to send back

After the run finishes, share:

- `results/anisotropic_cifar10_smallcnn_alpha0p5_utility.json`
- the terminal output showing final `epsilon`, `test_accuracy`, and `test_loss`

## Important note

This is a utility-oriented run, not a baseline-matched benchmark. If you want a
strict isotropic-vs-anisotropic comparison later, use the same model, batch
size, and public-pretraining setup for both runs and change only:

- `--alphas`
- `--public-subspace-rank`
- `--public-subspace-batches`
- `--public-subspace-center`
