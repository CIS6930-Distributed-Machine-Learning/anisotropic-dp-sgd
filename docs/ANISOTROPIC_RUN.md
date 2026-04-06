# Anisotropic Utility Run

This file is for the person running the anisotropic DP-SGD method when the
goal is practical utility rather than a strict apples-to-apples comparison with
the original baseline.

## Goal

Run a stronger CIFAR-10 configuration with:

- a smaller model that is easier to optimize under DP noise,
- a much larger logical batch size to improve signal-to-noise ratio,
- public pretraining over the full public split,
- a dedicated smaller batch size for public subspace estimation so the
  anisotropic basis sees many more public gradients than the private optimizer
  does,
- an uncentered public subspace so the dominant mean gradient direction is not
  removed before SVD,
- **gradient projection onto the signal subspace** so the noisy update is
  filtered to `r` dimensions — this is the primary utility lever,
- a larger subspace rank to capture more gradient structure,
- no energy gate (min-energy 0.0) so the subspace is always used,
- selective anisotropy so only convolution weights use the anisotropic basis,
- per-epoch public subspace refreshes so the basis tracks the model as it
  changes during training,
- no alpha decay so anisotropy remains active throughout training.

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
  --public-subspace-batch-size 128 \
  --eval-batch-size 256 \
  --physical-batch-size 16 \
  --learning-rate 0.5 \
  --weight-decay 0.0 \
  --momentum 0.9 \
  --max-grad-norm 1.0 \
  --noise-multiplier 1.0 \
  --delta 1e-5 \
  --alphas 1.0 \
  --public-fraction 0.1 \
  --public-subspace-rank 40 \
  --public-subspace-batches 64 \
  --public-subspace-center uncentered \
  --public-subspace-epochs 2 \
  --public-subspace-refresh-interval 1 \
  --public-subspace-gradient-source raw \
  --public-subspace-min-energy 0.0 \
  --anisotropic-parameter-patterns 'features.*.weight' 'classifier.weight' \
  --project-gradient-to-subspace \
  --public-pretrain-epochs 5 \
  --public-pretrain-learning-rate 0.05 \
  --seed 0 \
  --device cpu \
  --num-workers 0 \
  --output-json results/anisotropic_cifar10_smallcnn_projected.json
```

## Why this should work better

### The fundamental mechanism issue (and the fix)

The original anisotropic noise covariance is:

```
Σ = σ²(C/B)² · [I + α(I − UUᵀ)]
```

This means noise in **signal directions** (U) is **identical to baseline** — the same
variance, the same SNR. The extra `α` amplification only lands in orthogonal directions
where gradient signal is near zero anyway. SGD+momentum does not adapt to noise structure,
so this provides **zero utility improvement** over baseline by itself. That is why the
5-seed sweep showed anisotropic slightly below baseline.

The fix is `--project-gradient-to-subspace`. After computing `noisy_grad = grad + noise`,
the update is projected onto U:

```
update = U Uᵀ (grad + noise)
```

This removes the d−r noise dimensions entirely. Effective noise energy drops from `σ²·d`
to `σ²·r`. With r=20 and d≈35k (SmallCNN conv1 weights), that is a ~1750× reduction in
noise energy for the projected update.

### Why each setting changed from the previous run

- `--project-gradient-to-subspace` is the primary utility lever — without it, anisotropic
  noise does not improve SNR in signal directions.
- `--public-subspace-rank 40` (up from 20): doubles the signal directions retained after
  projection. With 64 batches, we have 63 informative dimensions, so rank=40 is fully
  supported. For the large conv layer (features.5.weight, d=73728), this gives a 1843×
  noise energy reduction vs 3686× at rank=20 — a better utility/filtering trade-off.
- `--anisotropic-parameter-patterns 'features.*.weight' 'classifier.weight'`: the final
  linear layer (classifier.weight, d=1280) now also gets projection. Its gradient has
  intrinsic rank ≤ num_classes=10, so projection reduces its noise energy by 1280/10=128×.
  This is the largest per-parameter noise reduction in the network.
- `alpha` is now automatically set to 0 for projected parameters inside the training loop
  (code change in trainer.py). Alpha adds noise only in orthogonal directions, which are
  discarded by projection anyway — skipping it saves compute with no effect on outputs.
- `--public-subspace-min-energy 0.0`: ensures the subspace is always used rather than
  silently disabled by an energy threshold gate.
- `small_cnn`, `batch-size 512`, `public-pretrain-epochs 5`, `public-subspace-batch-size
  128`, `public-subspace-center uncentered`, `public-subspace-epochs 2`, and
  `public-subspace-refresh-interval 1` are unchanged as they were already well-tuned.

## Current Best Full Result

This is the first full 10-epoch anisotropic setup in this repo that narrowly
beats the current isotropic utility baseline at the same privacy budget:

- anisotropic: `47.33%` test accuracy at `epsilon=2.2604`
- isotropic baseline: `47.28%` test accuracy at `epsilon=2.2604`

That is still only a seed-0 win, so it is not enough on its own to prove the
method is better. It is, however, the strongest fair comparison found so far.

## Optional follow-up sweep

If the run is stable, try one of these next:

- keep everything the same and change `--alphas 0.1`
- keep everything the same and change `--public-subspace-rank 1`
- keep everything the same and change `--public-subspace-batches 128`
- keep everything the same and change `--public-subspace-min-energy 0.95`
- keep everything the same and change `--alpha-decay-epochs 3`

Change only one knob at a time so the comparison stays interpretable.

## What to send back

After the run finishes, share:

- `results/anisotropic_cifar10_smallcnn_alpha0p05_decay_refresh.json`
- the terminal output showing final `epsilon`, `test_accuracy`, and `test_loss`

## How To Make The Claim Defensible

Once seed 0 looks good, run both this file and
[BASELINE_RUN.md](/Users/jatin.salve/Desktop/FL/code/anisotropic-dp-sgd/docs/BASELINE_RUN.md)
for seeds `0 1 2 3 4` and compare the mean test accuracy.

Example anisotropic seed sweep:

```bash
source .venv/bin/activate
for seed in 0 1 2 3 4; do
  PYTHONPATH=. python experiments/train_cifar.py \
    --dataset cifar10 \
    --data-root data \
    --model small_cnn \
    --epochs 10 \
    --batch-size 512 \
    --public-subspace-batch-size 128 \
    --eval-batch-size 256 \
    --physical-batch-size 16 \
    --learning-rate 0.5 \
    --weight-decay 0.0 \
    --momentum 0.9 \
    --max-grad-norm 1.0 \
    --noise-multiplier 1.0 \
    --delta 1e-5 \
    --alphas 1.0 \
    --public-fraction 0.1 \
    --public-subspace-rank 40 \
    --public-subspace-batches 64 \
    --public-subspace-center uncentered \
    --public-subspace-epochs 2 \
    --public-subspace-refresh-interval 1 \
    --public-subspace-gradient-source raw \
    --public-subspace-min-energy 0.0 \
    --anisotropic-parameter-patterns 'features.*.weight' 'classifier.weight' \
    --project-gradient-to-subspace \
    --public-pretrain-epochs 5 \
    --public-pretrain-learning-rate 0.05 \
    --seed "${seed}" \
    --device cpu \
    --num-workers 0 \
    --output-json "results/anisotropic_cifar10_smallcnn_projected_seed${seed}.json"
done
```

Then summarize the two groups:

```bash
source .venv/bin/activate
PYTHONPATH=. python experiments/compare_cifar_runs.py \
  --baseline-glob 'results/baseline_cifar10_smallcnn_utility_seed*.json' \
  --anisotropic-glob 'results/anisotropic_cifar10_smallcnn_projected_seed*.json'

# Expected: anisotropic mean > 46.13% (current baseline mean across 5 seeds)
```

That keeps the claim honest:

- same model,
- same optimizer,
- same public split,
- same privacy budget,
- same number of seeds,
- only the anisotropic mechanism changed.

## Important note

This is a utility-oriented run, not a baseline-matched benchmark. If you want a
strict isotropic-vs-anisotropic comparison later, keep the shared setup the
same between this file and
[BASELINE_RUN.md](/Users/jatin.salve/Desktop/FL/code/anisotropic-dp-sgd/docs/BASELINE_RUN.md):

- model and optimizer settings,
- public split and public pretraining,
- privacy budget,
- number of epochs,
- evaluation setup.

Then treat the anisotropic-only knobs as the thing under test:

- `--alphas`
- `--public-subspace-rank`
- `--public-subspace-batches`
- `--public-subspace-center`
- `--public-subspace-epochs`
- `--public-subspace-refresh-interval`
- `--public-subspace-gradient-source`
- `--public-subspace-min-energy`
- `--anisotropic-parameter-patterns`
- `--alpha-decay-epochs`
