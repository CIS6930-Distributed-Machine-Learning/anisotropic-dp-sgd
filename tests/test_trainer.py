import torch
import pytest
from torch.utils.data import DataLoader
from torchvision.datasets import FakeData
from torchvision.transforms import ToTensor

import anisotropic_dp_sgd.trainer as trainer_module
from anisotropic_dp_sgd import (
    DPClassifierConfig,
    SmallCIFARCNN,
    estimate_public_parameter_subspaces,
    train_private_classifier,
)


def make_loader(size: int, batch_size: int) -> DataLoader:
    dataset = FakeData(
        size=size,
        image_size=(3, 32, 32),
        num_classes=10,
        transform=ToTensor(),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=False)


def test_private_classifier_smoke_run() -> None:
    model = SmallCIFARCNN(num_classes=10)
    train_loader = make_loader(size=8, batch_size=4)
    test_loader = make_loader(size=8, batch_size=4)
    public_loader = make_loader(size=8, batch_size=4)

    artifacts = train_private_classifier(
        model,
        train_loader,
        test_loader,
        config=DPClassifierConfig(
            epochs=1,
            learning_rate=0.01,
            max_grad_norm=1.0,
            noise_multiplier=1.0,
            delta=1e-5,
            alpha=1.0,
            public_subspace_rank=2,
            public_subspace_batches=2,
            physical_batch_size=2,
            max_train_steps=2,
            max_eval_batches=1,
        ),
        device=torch.device("cpu"),
        public_loader=public_loader,
    )

    assert len(artifacts.history) == 1
    assert artifacts.epsilon > 0.0
    assert "features.0.weight" in artifacts.public_subspaces


def test_public_subspace_rank_is_limited_by_centered_snapshot_count() -> None:
    model = SmallCIFARCNN(num_classes=10)
    public_loader = make_loader(size=8, batch_size=4)

    public_subspaces = estimate_public_parameter_subspaces(
        model,
        public_loader,
        rank=2,
        max_batches=2,
        device=torch.device("cpu"),
    )

    for basis in public_subspaces.values():
        assert basis.shape[1] <= 1


def test_train_private_classifier_prefers_public_subspace_loader(monkeypatch) -> None:
    model = SmallCIFARCNN(num_classes=10)
    train_loader = make_loader(size=8, batch_size=4)
    test_loader = make_loader(size=8, batch_size=4)
    public_loader = make_loader(size=8, batch_size=4)
    public_subspace_loader = make_loader(size=6, batch_size=2)
    captured: dict[str, DataLoader | None] = {"loader": None}

    def fake_estimate(
        _model: torch.nn.Module,
        public_loader_arg: DataLoader | None,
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
        captured["loader"] = public_loader_arg
        return {
            name: torch.zeros((parameter.numel(), 0), dtype=torch.float32)
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }

    monkeypatch.setattr(trainer_module, "estimate_public_parameter_subspaces", fake_estimate)

    train_private_classifier(
        model,
        train_loader,
        test_loader,
        config=DPClassifierConfig(
            epochs=1,
            learning_rate=0.01,
            max_grad_norm=1.0,
            noise_multiplier=1.0,
            delta=1e-5,
            alpha=1.0,
            public_subspace_rank=2,
            public_subspace_batches=2,
            physical_batch_size=2,
            max_train_steps=1,
            max_eval_batches=1,
        ),
        device=torch.device("cpu"),
        public_loader=public_loader,
        public_subspace_loader=public_subspace_loader,
    )

    assert captured["loader"] is public_subspace_loader


def test_train_private_classifier_decays_alpha_by_epoch(monkeypatch) -> None:
    model = SmallCIFARCNN(num_classes=10)
    train_loader = make_loader(size=12, batch_size=4)
    test_loader = make_loader(size=8, batch_size=4)
    observed_alphas: list[float] = []
    batch_count = len(train_loader)
    parameter_count = sum(1 for parameter in model.parameters() if parameter.requires_grad)

    def fake_noise(
        parameter: torch.Tensor,
        *,
        basis: torch.Tensor | None,
        batch_size: int,
        max_grad_norm: float,
        noise_multiplier: float,
        alpha: float,
        clip_split: float = 0.0,
    ) -> torch.Tensor:
        observed_alphas.append(alpha)
        return torch.zeros_like(parameter)

    monkeypatch.setattr(trainer_module, "_sample_anisotropic_parameter_noise", fake_noise)

    train_private_classifier(
        model,
        train_loader,
        test_loader,
        config=DPClassifierConfig(
            epochs=3,
            learning_rate=0.01,
            max_grad_norm=1.0,
            noise_multiplier=1.0,
            delta=1e-5,
            alpha=0.6,
            alpha_decay_epochs=2,
            physical_batch_size=2,
            max_eval_batches=1,
        ),
        device=torch.device("cpu"),
    )

    epoch_alphas = observed_alphas[::parameter_count * batch_count]
    assert [round(alpha, 6) for alpha in epoch_alphas] == [0.6, 0.3, 0.0]


def test_train_private_classifier_refreshes_public_subspaces(monkeypatch) -> None:
    model = SmallCIFARCNN(num_classes=10)
    train_loader = make_loader(size=12, batch_size=4)
    test_loader = make_loader(size=8, batch_size=4)
    public_loader = make_loader(size=8, batch_size=4)
    call_count = {"estimate": 0}

    def fake_estimate(
        model_arg: torch.nn.Module,
        public_loader_arg: DataLoader | None,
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
        call_count["estimate"] += 1
        return {
            name: torch.zeros((parameter.numel(), 0), dtype=torch.float32)
            for name, parameter in model_arg.named_parameters()
            if parameter.requires_grad
        }

    monkeypatch.setattr(trainer_module, "estimate_public_parameter_subspaces", fake_estimate)

    train_private_classifier(
        model,
        train_loader,
        test_loader,
        config=DPClassifierConfig(
            epochs=3,
            learning_rate=0.01,
            max_grad_norm=1.0,
            noise_multiplier=1.0,
            delta=1e-5,
            alpha=0.2,
            public_subspace_rank=1,
            public_subspace_batches=1,
            public_subspace_refresh_interval=1,
            physical_batch_size=2,
            max_eval_batches=1,
        ),
        device=torch.device("cpu"),
        public_loader=public_loader,
    )

    assert call_count["estimate"] == 3


def test_train_private_classifier_warns_for_projection_alpha_and_raw_subspace_mismatch() -> None:
    model = SmallCIFARCNN(num_classes=10)
    train_loader = make_loader(size=8, batch_size=4)
    test_loader = make_loader(size=8, batch_size=4)
    public_loader = make_loader(size=8, batch_size=4)

    with pytest.warns(UserWarning, match="alpha noise is ignored in practice"):
        train_private_classifier(
            model,
            train_loader,
            test_loader,
            config=DPClassifierConfig(
                epochs=1,
                learning_rate=0.01,
                max_grad_norm=1.0,
                noise_multiplier=1.0,
                delta=1e-5,
                alpha=0.2,
                public_subspace_rank=1,
                public_subspace_batches=1,
                public_subspace_use_clipped_gradients=False,
                project_gradient_to_subspace=True,
                clip_split=0.25,
                physical_batch_size=2,
                max_eval_batches=1,
            ),
            device=torch.device("cpu"),
            public_loader=public_loader,
        )
