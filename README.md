# Anisotropic Noise Injection for DP-SGD

Reference implementation of the proposal in
`Anisotropic_Noise_Injection_for_Improving_Utility_in_Differentially_Private_SGD_Proposal.pdf`.

This repo now includes:

- public subspace estimation from public gradients,
- anisotropic Gaussian noise sampling with the privacy-floor constraint,
- per-example gradient clipping and noisy averaging,
- a runnable end-to-end private linear regression example,
- a PyTorch DP classifier trainer with microbatch clipping,
- Opacus-backed privacy accounting,
- CIFAR model/data utilities and a CLI experiment script,
- tests for the core math.

## Setup

Create and activate a virtual environment, then install the package:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
```

## Core idea

The implementation uses the covariance

```text
Sigma = sigma^2 * (C / B)^2 * [I + alpha * (I - U U^T)]
```

where:

- `U` is a fixed orthonormal basis estimated from public data,
- variance inside `span(U)` matches isotropic DP-SGD,
- variance in the orthogonal complement is amplified by `1 + alpha`.

This scaling matches the interpretation in the proposal: the minimum directional
variance remains equal to standard DP-SGD, so the privacy floor is unchanged.

## Package layout

- `anisotropic_dp_sgd/subspace.py`: public subspace estimation and projection
- `anisotropic_dp_sgd/mechanism.py`: clipping and anisotropic Gaussian mechanism
- `anisotropic_dp_sgd/linear_regression.py`: end-to-end training demo logic
- `anisotropic_dp_sgd/models.py`: CIFAR-ready models
- `anisotropic_dp_sgd/data.py`: CIFAR data loader construction
- `anisotropic_dp_sgd/privacy.py`: Opacus RDP accountant wrapper
- `anisotropic_dp_sgd/trainer.py`: PyTorch DP classifier training loop
- `examples/private_linear_regression.py`: runnable experiment script
- `experiments/train_cifar.py`: CIFAR anisotropic-vs-isotropic experiment CLI
- `tests/`: basic verification of the implementation

## Run the example

```bash
source .venv/bin/activate
PYTHONPATH=. python examples/private_linear_regression.py
```

The example trains a small private linear regression model twice:

- once with isotropic noise (`alpha=0`),
- once with anisotropic noise (`alpha=4`).

It prints the final loss and checks that the privacy floor condition holds.

## Run CIFAR experiments

```bash
source .venv/bin/activate
PYTHONPATH=. python experiments/train_cifar.py \
  --dataset cifar10 \
  --model resnet18 \
  --download \
  --epochs 5 \
  --batch-size 16 \
  --physical-batch-size 4 \
  --noise-multiplier 1.0 \
  --alphas 0.0 4.0 \
  --public-fraction 0.1 \
  --public-subspace-rank 4 \
  --public-subspace-batches 4
```

Notes:

- `physical_batch_size` controls microbatching for per-sample gradient computation.
- `public_fraction` is a convenience split for experimentation, not a privacy-valid
  substitute for genuinely public data.
- ResNet runs are much heavier than the small NumPy demo, especially on CPU.

## Run the tests

```bash
source .venv/bin/activate
PYTHONPATH=. pytest
```
