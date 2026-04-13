from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from anisotropic_dp_sgd import (
    DPClassifierConfig,
    build_cifar_loaders,
    build_cifar_model,
    train_private_classifier,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CIFAR models with anisotropic DP-SGD.")
    parser.add_argument("--dataset", default="cifar10", choices=["cifar10", "cifar100"])
    parser.add_argument("--data-root", default="./data")
    parser.add_argument("--download", action="store_true")
    parser.add_argument(
        "--model",
        default="resnet18",
        choices=["small_cnn", "small_cnn_gn", "resnet18", "resnet34"],
    )
    parser.add_argument("--pretrained", action="store_true", default=False)
    parser.add_argument("--freeze-backbone", action="store_true", default=False)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--public-subspace-batch-size", type=int)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--physical-batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--optimizer", default="sgd", choices=["sgd", "adam"])
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--noise-multiplier", type=float, default=1.0)
    parser.add_argument("--delta", type=float, default=1e-5)
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.0, 4.0])
    parser.add_argument("--public-fraction", type=float, default=0.0)
    parser.add_argument("--public-subspace-rank", type=int, default=0)
    parser.add_argument("--public-subspace-batches", type=int, default=0)
    parser.add_argument(
        "--public-subspace-center",
        choices=["centered", "uncentered"],
        default="centered",
    )
    parser.add_argument("--public-subspace-epochs", type=int, default=1)
    parser.add_argument("--public-subspace-refresh-interval", type=int, default=0)
    parser.add_argument(
        "--public-subspace-gradient-source",
        choices=["clipped", "raw"],
        default="clipped",
    )
    parser.add_argument("--public-subspace-min-energy", type=float, default=0.0)
    parser.add_argument("--anisotropic-parameter-patterns", nargs="*", default=[])
    parser.add_argument("--alpha-decay-epochs", type=int, default=0)
    parser.add_argument("--project-gradient-to-subspace", action="store_true", default=False)
    parser.add_argument("--clip-split", type=float, default=0.0)
    parser.add_argument("--lr-schedule", default="none", choices=["none", "cosine"])
    parser.add_argument("--public-pretrain-epochs", type=int, default=0)
    parser.add_argument("--public-pretrain-learning-rate", type=float)
    parser.add_argument("--public-pretrain-max-batches", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-train-steps", type=int)
    parser.add_argument("--max-eval-batches", type=int)
    parser.add_argument("--output-json", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    device = torch.device(args.device)
    loaders = build_cifar_loaders(
        args.dataset,
        data_root=args.data_root,
        batch_size=args.batch_size,
        public_subspace_batch_size=args.public_subspace_batch_size,
        eval_batch_size=args.eval_batch_size,
        public_fraction=args.public_fraction,
        num_workers=args.num_workers,
        download=args.download,
        seed=args.seed,
    )

    results: list[dict[str, object]] = []
    for alpha in args.alphas:
        model = build_cifar_model(
            args.model,
            num_classes=loaders.num_classes,
            pretrained=args.pretrained,
            freeze_backbone=args.freeze_backbone,
        )
        config = DPClassifierConfig(
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            max_grad_norm=args.max_grad_norm,
            noise_multiplier=args.noise_multiplier,
            delta=args.delta,
            alpha=alpha,
            public_subspace_rank=args.public_subspace_rank,
            public_subspace_batches=args.public_subspace_batches,
            physical_batch_size=args.physical_batch_size,
            weight_decay=args.weight_decay,
            momentum=args.momentum,
            optimizer_type=args.optimizer,
            public_pretrain_epochs=args.public_pretrain_epochs,
            public_pretrain_learning_rate=args.public_pretrain_learning_rate,
            public_pretrain_max_batches=args.public_pretrain_max_batches,
            public_subspace_center=args.public_subspace_center == "centered",
            public_subspace_epochs=args.public_subspace_epochs,
            public_subspace_refresh_interval=args.public_subspace_refresh_interval,
            public_subspace_use_clipped_gradients=args.public_subspace_gradient_source == "clipped",
            public_subspace_min_energy=args.public_subspace_min_energy,
            anisotropic_parameter_patterns=tuple(args.anisotropic_parameter_patterns),
            alpha_decay_epochs=args.alpha_decay_epochs,
            project_gradient_to_subspace=args.project_gradient_to_subspace,
            clip_split=args.clip_split,
            lr_schedule=args.lr_schedule,
            max_train_steps=args.max_train_steps,
            max_eval_batches=args.max_eval_batches,
        )
        artifacts = train_private_classifier(
            model,
            loaders.train_loader,
            loaders.test_loader,
            config=config,
            device=device,
            public_loader=loaders.public_loader,
            public_subspace_loader=loaders.public_subspace_loader,
        )

        summary = {
            "seed": args.seed,
            "alpha": alpha,
            "epsilon": artifacts.epsilon,
            "final_metrics": artifacts.history[-1],
            "public_size": loaders.public_size,
            "private_train_size": loaders.private_train_size,
        }
        results.append(summary)
        print(json.dumps(summary, indent=2))

    if args.output_json is not None:
        args.output_json.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
