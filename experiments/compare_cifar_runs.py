from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare baseline and anisotropic CIFAR run summaries across seeds.",
    )
    parser.add_argument("--baseline-glob", required=True)
    parser.add_argument("--anisotropic-glob", required=True)
    parser.add_argument("--metric", default="test_accuracy")
    return parser.parse_args()


def _load_summary(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text())
    if isinstance(payload, list):
        if len(payload) != 1:
            raise ValueError(f"{path} must contain exactly one result entry")
        payload = payload[0]
    if not isinstance(payload, dict):
        raise ValueError(f"{path} does not contain a result object")
    return payload


def _collect_runs(pattern: str) -> dict[int, dict[str, object]]:
    paths = sorted(Path().glob(pattern))
    if not paths:
        raise ValueError(f"No files matched pattern: {pattern}")

    runs: dict[int, dict[str, object]] = {}
    for path in paths:
        summary = _load_summary(path)
        seed = summary.get("seed")
        if not isinstance(seed, int):
            raise ValueError(f"{path} is missing integer field 'seed'")
        if seed in runs:
            raise ValueError(f"Duplicate seed {seed} for pattern {pattern}")
        summary["path"] = str(path)
        runs[seed] = summary
    return runs


def _metric_value(summary: dict[str, object], metric: str) -> float:
    final_metrics = summary.get("final_metrics")
    if not isinstance(final_metrics, dict) or metric not in final_metrics:
        raise ValueError(f"Missing metric '{metric}' in {summary.get('path', '<unknown>')}")
    value = final_metrics[metric]
    if not isinstance(value, (int, float)):
        raise ValueError(f"Metric '{metric}' in {summary.get('path', '<unknown>')} is not numeric")
    return float(value)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = _mean(values)
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return math.sqrt(variance)


def _print_group(label: str, runs: dict[int, dict[str, object]], metric: str) -> list[float]:
    print(f"{label}:")
    values: list[float] = []
    for seed in sorted(runs):
        value = _metric_value(runs[seed], metric)
        values.append(value)
        print(f"  seed {seed}: {value:.4f}  ({runs[seed]['path']})")
    print(f"  mean={_mean(values):.4f}  std={_std(values):.4f}  n={len(values)}")
    print()
    return values


def main() -> None:
    args = parse_args()
    baseline_runs = _collect_runs(args.baseline_glob)
    anisotropic_runs = _collect_runs(args.anisotropic_glob)

    print(f"Comparing metric: {args.metric}")
    print()

    baseline_values = _print_group("Baseline", baseline_runs, args.metric)
    anisotropic_values = _print_group("Anisotropic", anisotropic_runs, args.metric)

    shared_seeds = sorted(set(baseline_runs) & set(anisotropic_runs))
    if not shared_seeds:
        raise ValueError("No shared seeds between baseline and anisotropic runs")

    paired_deltas = [
        _metric_value(anisotropic_runs[seed], args.metric)
        - _metric_value(baseline_runs[seed], args.metric)
        for seed in shared_seeds
    ]

    print("Paired deltas (anisotropic - baseline):")
    for seed, delta in zip(shared_seeds, paired_deltas):
        print(f"  seed {seed}: {delta:+.4f}")
    print()
    print(
        "Summary:"
        f" baseline_mean={_mean(baseline_values):.4f}"
        f" anisotropic_mean={_mean(anisotropic_values):.4f}"
        f" mean_delta={_mean(paired_deltas):+.4f}"
        f" shared_seeds={len(shared_seeds)}"
    )


if __name__ == "__main__":
    main()
