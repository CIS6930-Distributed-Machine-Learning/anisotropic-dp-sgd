import torch
from torch.utils.data import DataLoader
from torchvision.datasets import FakeData
from torchvision.transforms import ToTensor

from anisotropic_dp_sgd import DPClassifierConfig, SmallCIFARCNN, train_private_classifier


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
