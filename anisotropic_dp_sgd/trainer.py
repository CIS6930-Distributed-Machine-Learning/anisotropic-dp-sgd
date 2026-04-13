from __future__ import annotations

import fnmatch
import math
import random
import warnings
from collections import OrderedDict
from dataclasses import dataclass
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.func import functional_call, grad, vmap
from torch.utils.data import DataLoader
from tqdm import tqdm

from .privacy import PrivacyConfig, PrivacyTracker


TensorDict = OrderedDict[str, torch.Tensor]


@dataclass(frozen=True)
class DPClassifierConfig:
    epochs: int
    learning_rate: float
    max_grad_norm: float
    noise_multiplier: float
    delta: float
    alpha: float = 0.0
    public_subspace_rank: int = 0
    public_subspace_batches: int = 0
    physical_batch_size: int = 8
    weight_decay: float = 0.0
    momentum: float = 0.0
    optimizer_type: str = "sgd"
    public_pretrain_epochs: int = 0
    public_pretrain_learning_rate: float | None = None
    public_pretrain_max_batches: int | None = None
    public_subspace_center: bool = True
    public_subspace_epochs: int = 1
    public_subspace_use_clipped_gradients: bool = True
    public_subspace_min_energy: float = 0.0
    public_subspace_refresh_interval: int = 0
    anisotropic_parameter_patterns: tuple[str, ...] = ()
    alpha_decay_epochs: int = 0
    project_gradient_to_subspace: bool = False
    clip_split: float = 0.0
    lr_schedule: str = "none"
    max_train_steps: int | None = None
    max_eval_batches: int | None = None

    def __post_init__(self) -> None:
        if self.epochs <= 0:
            raise ValueError("epochs must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive")
        if self.noise_multiplier <= 0:
            raise ValueError("noise_multiplier must be positive")
        if self.alpha < 0:
            raise ValueError("alpha must be non-negative")
        if self.public_subspace_rank < 0:
            raise ValueError("public_subspace_rank must be non-negative")
        if self.public_subspace_batches < 0:
            raise ValueError("public_subspace_batches must be non-negative")
        if self.physical_batch_size <= 0:
            raise ValueError("physical_batch_size must be positive")
        if self.public_pretrain_max_batches is not None and self.public_pretrain_max_batches <= 0:
            raise ValueError("public_pretrain_max_batches must be positive when provided")
        if self.public_subspace_epochs <= 0:
            raise ValueError("public_subspace_epochs must be positive")
        if not (0.0 <= self.public_subspace_min_energy <= 1.0):
            raise ValueError("public_subspace_min_energy must lie in [0, 1]")
        if self.public_subspace_refresh_interval < 0:
            raise ValueError("public_subspace_refresh_interval must be non-negative")
        if self.alpha_decay_epochs < 0:
            raise ValueError("alpha_decay_epochs must be non-negative")
        if self.optimizer_type not in ("sgd", "adam"):
            raise ValueError("optimizer_type must be 'sgd' or 'adam'")
        if not (0.0 <= self.clip_split < 1.0):
            raise ValueError("clip_split must be in [0, 1)")
        if self.lr_schedule not in ("none", "cosine"):
            raise ValueError("lr_schedule must be 'none' or 'cosine'")


@dataclass
class DPTrainingArtifacts:
    model: nn.Module
    public_subspaces: dict[str, torch.Tensor]
    history: list[dict[str, float]]
    epsilon: float


def _named_trainable_parameters(model: nn.Module) -> list[tuple[str, nn.Parameter]]:
    return [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]


def _parameter_matches_patterns(name: str, patterns: tuple[str, ...]) -> bool:
    if not patterns:
        return True
    return any(fnmatch.fnmatch(name, pattern) for pattern in patterns)


def _extract_functional_state(model: nn.Module) -> tuple[TensorDict, TensorDict]:
    params = OrderedDict(
        (name, parameter.detach())
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    )
    buffers = OrderedDict(
        (name, buffer.detach())
        for name, buffer in model.named_buffers()
    )
    return params, buffers


def _single_example_loss(
    params: TensorDict,
    buffers: TensorDict,
    model: nn.Module,
    sample: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    logits = functional_call(model, (params, buffers), (sample.unsqueeze(0),))
    return F.cross_entropy(logits, target.unsqueeze(0), reduction="mean")


def compute_per_sample_gradients(
    model: nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
) -> TensorDict:
    params, buffers = _extract_functional_state(model)
    grad_fn = grad(_single_example_loss)
    return vmap(grad_fn, in_dims=(None, None, None, 0, 0))(params, buffers, model, inputs, targets)


def _compute_clip_factors(per_sample_gradients: TensorDict, max_grad_norm: float) -> torch.Tensor:
    example_count = next(iter(per_sample_gradients.values())).shape[0]
    squared_norms = torch.zeros(example_count, device=next(iter(per_sample_gradients.values())).device)
    for gradient in per_sample_gradients.values():
        squared_norms += gradient.reshape(example_count, -1).pow(2).sum(dim=1)

    norms = torch.sqrt(squared_norms + 1e-12)
    return torch.clamp(max_grad_norm / norms, max=1.0)


def _apply_directional_clipping(
    clipped: torch.Tensor,
    basis: torch.Tensor,
    clip_split: float,
    max_grad_norm: float,
) -> torch.Tensor:
    """
    Per-sample directional clipping: tighter bound C_s in the signal subspace,
    looser bound C_o = sqrt(C^2 - C_s^2) in the orthogonal complement.

    This reduces the sensitivity in signal directions from C to C_s, allowing
    the corresponding noise to be scaled down to sqrt(2)*sigma*C_s/B while the
    composed RDP equals that of standard DP-SGD at noise multiplier sigma.

    clipped: (chunk_size, *param_shape) — already L2-clipped to max_grad_norm.
    """
    chunk_size = clipped.shape[0]
    flat = clipped.view(chunk_size, -1)                        # (N, d)
    basis_d = basis.to(device=clipped.device, dtype=clipped.dtype)

    C_s = clip_split * max_grad_norm
    C_o = math.sqrt(1.0 - clip_split ** 2) * max_grad_norm

    coeffs = flat @ basis_d                                    # (N, r)
    signal = coeffs @ basis_d.T                                # (N, d)
    ortho = flat - signal                                      # (N, d)

    norm_s = signal.norm(dim=1, keepdim=True).clamp(min=1e-12)
    norm_o = ortho.norm(dim=1, keepdim=True).clamp(min=1e-12)
    scale_s = (C_s / norm_s).clamp(max=1.0)
    scale_o = (C_o / norm_o).clamp(max=1.0)

    return (scale_s * signal + scale_o * ortho).view_as(clipped)


def _sample_anisotropic_parameter_noise(
    parameter: torch.Tensor,
    *,
    basis: torch.Tensor | None,
    batch_size: int,
    max_grad_norm: float,
    noise_multiplier: float,
    alpha: float,
    clip_split: float = 0.0,
) -> torch.Tensor:
    base_std = noise_multiplier * max_grad_norm / batch_size

    if clip_split > 0.0 and basis is not None and basis.numel() > 0:
        # Directional clipping noise: each subspace uses sqrt(2)*sigma noise multiplier
        # so the RDP composition equals standard DP-SGD at noise_multiplier sigma.
        C_s = clip_split * max_grad_norm
        C_o = math.sqrt(1.0 - clip_split ** 2) * max_grad_norm
        std_s = math.sqrt(2.0) * noise_multiplier * C_s / batch_size
        std_o = math.sqrt(2.0) * noise_multiplier * C_o / batch_size

        basis_d = basis.to(device=parameter.device, dtype=parameter.dtype)
        d = parameter.numel()

        z_signal = torch.randn(basis_d.shape[1], device=parameter.device, dtype=parameter.dtype)
        noise_signal = (basis_d @ (z_signal * std_s)).view_as(parameter)

        z_ortho = torch.randn(d, device=parameter.device, dtype=parameter.dtype)
        proj = basis_d @ (basis_d.T @ z_ortho)
        noise_ortho = ((z_ortho - proj) * std_o).view_as(parameter)

        return noise_signal + noise_ortho

    noise = torch.randn_like(parameter) * base_std

    if alpha == 0.0 or basis is None or basis.numel() == 0:
        return noise

    flat_extra = torch.randn(parameter.numel(), device=parameter.device, dtype=parameter.dtype)
    flat_extra *= base_std * math.sqrt(alpha)

    basis_device = basis.to(device=parameter.device, dtype=parameter.dtype)
    projected = basis_device @ (basis_device.T @ flat_extra)
    orthogonal_extra = flat_extra - projected
    return noise + orthogonal_extra.view_as(parameter)


def _compute_clipped_average_gradients(
    model: nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    *,
    max_grad_norm: float,
    physical_batch_size: int,
    subspaces: dict[str, torch.Tensor] | None = None,
    clip_split: float = 0.0,
    anisotropic_parameter_patterns: tuple[str, ...] = (),
) -> TensorDict:
    parameter_items = _named_trainable_parameters(model)
    batch_size = targets.size(0)
    device = inputs.device
    clipped_sums = OrderedDict(
        (name, torch.zeros_like(parameter, device=device))
        for name, parameter in parameter_items
    )

    for start in range(0, batch_size, physical_batch_size):
        end = min(start + physical_batch_size, batch_size)
        chunk_inputs = inputs[start:end]
        chunk_targets = targets[start:end]
        grad_samples = compute_per_sample_gradients(model, chunk_inputs, chunk_targets)
        clip_factors = _compute_clip_factors(grad_samples, max_grad_norm)

        for name, gradient in grad_samples.items():
            view_shape = (gradient.shape[0],) + (1,) * (gradient.ndim - 1)
            clipped = gradient * clip_factors.view(view_shape)

            if (
                clip_split > 0.0
                and subspaces is not None
                and _parameter_matches_patterns(name, anisotropic_parameter_patterns)
            ):
                basis = subspaces.get(name)
                if basis is not None and basis.numel() > 0:
                    clipped = _apply_directional_clipping(
                        clipped, basis, clip_split, max_grad_norm
                    )

            clipped_sums[name] += clipped.sum(dim=0)

    return OrderedDict(
        (name, clipped_sums[name] / batch_size)
        for name, _ in parameter_items
    )


def _informative_subspace_rank(
    singular_values: torch.Tensor,
    *,
    atol: float = 1e-8,
    rtol: float = 1e-5,
) -> int:
    if singular_values.numel() == 0:
        return 0

    threshold = max(atol, float(singular_values.max().item()) * rtol)
    return int((singular_values > threshold).sum().item())


def _explained_energy_ratio(singular_values: torch.Tensor, rank: int) -> float:
    if singular_values.numel() == 0 or rank <= 0:
        return 0.0

    squared = singular_values.pow(2)
    total_energy = float(squared.sum().item())
    if total_energy <= 0.0:
        return 0.0
    return float(squared[:rank].sum().item() / total_energy)


def _resolve_epoch_alpha(
    *,
    base_alpha: float,
    epoch: int,
    decay_epochs: int,
) -> float:
    if base_alpha == 0.0 or decay_epochs == 0:
        return base_alpha

    decay_progress = min(max(epoch - 1, 0) / decay_epochs, 1.0)
    return base_alpha * (1.0 - decay_progress)


@contextmanager
def _preserve_rng_state() -> None:
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.random.set_rng_state(torch_state)


def estimate_public_parameter_subspaces(
    model: nn.Module,
    public_loader: DataLoader | None,
    *,
    rank: int,
    max_batches: int,
    device: torch.device,
    center: bool = True,
    epochs: int = 1,
    use_clipped_gradients: bool = True,
    max_grad_norm: float = 1.0,
    physical_batch_size: int = 8,
    min_energy: float = 0.0,
    anisotropic_parameter_patterns: tuple[str, ...] = (),
) -> dict[str, torch.Tensor]:
    """
    Estimate a low-rank basis per parameter tensor from public batch-average gradients.

    This is a pragmatic, memory-aware approximation for deep networks. The resulting
    covariance is block-diagonal across parameter tensors, with each block keeping the
    isotropic privacy floor.
    """

    parameter_items = _named_trainable_parameters(model)
    subspaces = {
        name: torch.zeros((parameter.numel(), 0), dtype=torch.float32)
        for name, parameter in parameter_items
    }
    if public_loader is None or rank == 0 or max_batches == 0:
        return subspaces

    snapshots: dict[str, list[torch.Tensor]] = {name: [] for name, _ in parameter_items}
    original_training_mode = model.training
    model.train()

    processed_batches = 0
    total_batches = min(max_batches, len(public_loader) * epochs)
    pbar = tqdm(
        total=total_batches,
        desc=f"Estimating public subspace for {total_batches} batches",
    )
    for _ in range(epochs):
        for inputs, targets in public_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            if use_clipped_gradients:
                average_gradients = _compute_clipped_average_gradients(
                    model,
                    inputs,
                    targets,
                    max_grad_norm=max_grad_norm,
                    physical_batch_size=physical_batch_size,
                )
                for name, gradient in average_gradients.items():
                    if not _parameter_matches_patterns(name, anisotropic_parameter_patterns):
                        continue
                    snapshots[name].append(gradient.detach().flatten().cpu())
            else:
                model.zero_grad(set_to_none=True)
                logits = model(inputs)
                loss = F.cross_entropy(logits, targets, reduction="mean")
                loss.backward()

                for name, parameter in parameter_items:
                    if not _parameter_matches_patterns(name, anisotropic_parameter_patterns):
                        continue
                    if parameter.grad is None:
                        continue
                    snapshots[name].append(parameter.grad.detach().flatten().cpu())

            processed_batches += 1
            pbar.update(1)
            if processed_batches >= max_batches:
                break
        if processed_batches >= max_batches:
            break
    pbar.close()

    model.zero_grad(set_to_none=True)
    model.train(original_training_mode)

    max_identifiable_rank = max(processed_batches - 1, 0) if center else processed_batches
    if center and rank > max_identifiable_rank:
        warnings.warn(
            "Requested public_subspace_rank exceeds the informative rank supported by the "
            f"{processed_batches} centered public gradient snapshots. At most "
            f"{max_identifiable_rank} directions can be estimated reliably, so anisotropic "
            "noise will be guided by a much smaller public subspace than requested.",
            stacklevel=2,
        )

    for name, parameter in parameter_items:
        grads = snapshots[name]
        if not grads:
            continue

        gradient_matrix = torch.stack(grads, dim=0)
        if center:
            gradient_matrix = gradient_matrix - gradient_matrix.mean(dim=0, keepdim=True)

        _, singular_values, vh = torch.linalg.svd(gradient_matrix, full_matrices=False)
        informative_rank = _informative_subspace_rank(singular_values)
        effective_rank = min(rank, informative_rank, max_identifiable_rank, gradient_matrix.shape[1])
        if effective_rank == 0:
            continue
        if _explained_energy_ratio(singular_values, effective_rank) < min_energy:
            continue

        subspaces[name] = vh[:effective_rank].T.contiguous()

    return subspaces


def pretrain_on_public_data(
    model: nn.Module,
    public_loader: DataLoader | None,
    *,
    epochs: int,
    learning_rate: float,
    device: torch.device,
    weight_decay: float = 0.0,
    max_batches: int | None = None,
) -> None:
    if public_loader is None or epochs == 0:
        return

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
        momentum=0.9,
    )
    model.train()

    for epoch in range(1, epochs + 1):
        pbar = tqdm(public_loader, desc=f"Public pretrain epoch {epoch}/{epochs}")
        for batch_index, (inputs, targets) in enumerate(pbar):
            inputs = inputs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = F.cross_entropy(logits, targets, reduction="mean")
            loss.backward()
            optimizer.step()

            if max_batches is not None and batch_index + 1 >= max_batches:
                break


@torch.no_grad()
def evaluate_classifier(
    model: nn.Module,
    data_loader: DataLoader,
    *,
    device: torch.device,
    max_batches: int | None = None,
) -> dict[str, float]:
    model.eval()
    total_examples = 0
    total_correct = 0
    total_loss = 0.0

    for batch_index, (inputs, targets) in enumerate(data_loader):
        inputs = inputs.to(device)
        targets = targets.to(device)

        logits = model(inputs)
        total_loss += float(F.cross_entropy(logits, targets, reduction="sum"))
        total_correct += int((logits.argmax(dim=1) == targets).sum().item())
        total_examples += targets.size(0)

        if max_batches is not None and batch_index + 1 >= max_batches:
            break

    model.train()
    return {
        "loss": total_loss / max(total_examples, 1),
        "accuracy": total_correct / max(total_examples, 1),
    }


def train_private_classifier(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    *,
    config: DPClassifierConfig,
    device: torch.device,
    public_loader: DataLoader | None = None,
    public_subspace_loader: DataLoader | None = None,
) -> DPTrainingArtifacts:
    model = model.to(device)

    if config.project_gradient_to_subspace and config.alpha > 0.0:
        warnings.warn(
            "project_gradient_to_subspace discards orthogonal directions after noise is added, "
            "so the extra anisotropic alpha noise is ignored in practice. Projection runs are "
            "therefore testing gradient projection, not orthogonal anisotropic noise.",
            stacklevel=2,
        )
    if 0.0 < config.clip_split < 0.5:
        warnings.warn(
            "clip_split below 0.5 gives the signal subspace less than half of max_grad_norm, "
            "which can heavily attenuate useful gradient components and often hurts utility. "
            "Try a more conservative value like 0.7-0.95 first.",
            stacklevel=2,
        )
    if (
        not config.public_subspace_use_clipped_gradients
        and (config.alpha > 0.0 or config.clip_split > 0.0 or config.project_gradient_to_subspace)
    ):
        warnings.warn(
            "Public subspaces are being estimated from raw gradients while private training uses "
            "clipped gradients. This mismatch can make the learned subspace a poor guide for the "
            "private mechanism; consider --public-subspace-gradient-source clipped.",
            stacklevel=2,
        )

    if config.public_pretrain_epochs > 0:
        pretrain_on_public_data(
            model,
            public_loader,
            epochs=config.public_pretrain_epochs,
            learning_rate=config.public_pretrain_learning_rate or config.learning_rate,
            device=device,
            weight_decay=config.weight_decay,
            max_batches=config.public_pretrain_max_batches,
        )

    def refresh_public_subspaces() -> dict[str, torch.Tensor]:
        with _preserve_rng_state():
            return estimate_public_parameter_subspaces(
                model,
                public_subspace_loader or public_loader,
                rank=config.public_subspace_rank,
                max_batches=config.public_subspace_batches,
                device=device,
                center=config.public_subspace_center,
                epochs=config.public_subspace_epochs,
                use_clipped_gradients=config.public_subspace_use_clipped_gradients,
                max_grad_norm=config.max_grad_norm,
                physical_batch_size=config.physical_batch_size,
                min_energy=config.public_subspace_min_energy,
                anisotropic_parameter_patterns=config.anisotropic_parameter_patterns,
            )

    public_subspaces = refresh_public_subspaces()

    if config.optimizer_type == "adam":
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
    else:
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
            momentum=config.momentum,
        )
    scheduler = None
    if config.lr_schedule == "cosine":
        total_steps = config.epochs * len(train_loader)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_steps,
        )

    privacy = PrivacyTracker(PrivacyConfig(delta=config.delta))
    parameter_items = _named_trainable_parameters(model)

    history: list[dict[str, float]] = []
    step_count = 0
    for epoch in range(1, config.epochs + 1):
        epoch_alpha = _resolve_epoch_alpha(
            base_alpha=config.alpha,
            epoch=epoch,
            decay_epochs=config.alpha_decay_epochs,
        )
        subspace_active = epoch_alpha > 0.0 or config.clip_split > 0.0 or config.project_gradient_to_subspace
        if (
            epoch > 1
            and subspace_active
            and config.public_subspace_refresh_interval > 0
            and (epoch - 1) % config.public_subspace_refresh_interval == 0
        ):
            public_subspaces = refresh_public_subspaces()

        model.train()
        running_loss = 0.0
        running_correct = 0
        running_examples = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{config.epochs}")
        for inputs, targets in pbar:
            inputs = inputs.to(device)
            targets = targets.to(device)
            batch_size = targets.size(0)

            logits = model(inputs)
            batch_loss = F.cross_entropy(logits, targets, reduction="mean")
            running_loss += float(batch_loss.item()) * batch_size
            running_correct += int((logits.argmax(dim=1) == targets).sum().item())
            running_examples += batch_size

            optimizer.zero_grad(set_to_none=True)
            average_gradients = _compute_clipped_average_gradients(
                model,
                inputs,
                targets,
                max_grad_norm=config.max_grad_norm,
                physical_batch_size=config.physical_batch_size,
                subspaces=public_subspaces if config.clip_split > 0.0 else None,
                clip_split=config.clip_split,
                anisotropic_parameter_patterns=config.anisotropic_parameter_patterns,
            )
            for name, parameter in parameter_items:
                average_gradient = average_gradients[name]
                basis = None
                if _parameter_matches_patterns(name, config.anisotropic_parameter_patterns):
                    basis = public_subspaces.get(name)

                # When projecting to the subspace, alpha adds noise only in
                # orthogonal directions which are then discarded — skip it.
                will_project = (
                    config.project_gradient_to_subspace
                    and basis is not None
                    and basis.numel() > 0
                )
                noise_alpha = 0.0 if will_project else epoch_alpha

                noise = _sample_anisotropic_parameter_noise(
                    parameter,
                    basis=basis,
                    batch_size=batch_size,
                    max_grad_norm=config.max_grad_norm,
                    noise_multiplier=config.noise_multiplier,
                    alpha=noise_alpha,
                    clip_split=config.clip_split,
                )
                noisy_grad = average_gradient + noise
                if will_project:
                    basis_d = basis.to(device=parameter.device, dtype=parameter.dtype)
                    flat = noisy_grad.flatten()
                    flat = basis_d @ (basis_d.T @ flat)
                    noisy_grad = flat.view_as(noisy_grad)
                parameter.grad = noisy_grad

            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            privacy.step(
                noise_multiplier=config.noise_multiplier,
                sample_rate=batch_size / len(train_loader.dataset),
            )
            step_count += 1

            pbar.set_postfix({
                "loss": f"{running_loss / max(running_examples, 1):.4f}",
                "acc": f"{running_correct / max(running_examples, 1):.4f}",
            })
            if config.max_train_steps is not None and step_count >= config.max_train_steps:
                break

        train_metrics = {
            "loss": running_loss / max(running_examples, 1),
            "accuracy": running_correct / max(running_examples, 1),
        }
        test_metrics = evaluate_classifier(
            model,
            test_loader,
            device=device,
            max_batches=config.max_eval_batches,
        )
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": train_metrics["loss"],
                "train_accuracy": train_metrics["accuracy"],
                "test_loss": test_metrics["loss"],
                "test_accuracy": test_metrics["accuracy"],
                "epsilon": privacy.epsilon(),
                "effective_alpha": epoch_alpha,
            }
        )

        if config.max_train_steps is not None and step_count >= config.max_train_steps:
            break

    return DPTrainingArtifacts(
        model=model,
        public_subspaces=public_subspaces,
        history=history,
        epsilon=privacy.epsilon(),
    )
