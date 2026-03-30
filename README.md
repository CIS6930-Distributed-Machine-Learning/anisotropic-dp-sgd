# Anisotropic Noise Injection for DP-SGD

Reference implementation of the proposal in
`Anisotropic_Noise_Injection_for_Improving_Utility_in_Differentially_Private_SGD_Proposal.pdf`.

This repo now includes:

- public subspace estimation from public gradients,
- anisotropic Gaussian noise sampling with the privacy-floor constraint,
- per-example gradient clipping and noisy averaging,
- a runnable end-to-end private linear regression example,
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
- `examples/private_linear_regression.py`: runnable experiment script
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

## Run the tests

```bash
source .venv/bin/activate
PYTHONPATH=. pytest
```
