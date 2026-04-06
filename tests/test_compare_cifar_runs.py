import json
import subprocess
import sys
from pathlib import Path


def write_summary(path: Path, *, seed: int, test_accuracy: float) -> None:
    payload = [
        {
            "seed": seed,
            "alpha": 0.0,
            "epsilon": 1.0,
            "final_metrics": {
                "test_accuracy": test_accuracy,
            },
            "public_size": 5000,
            "private_train_size": 45000,
        }
    ]
    path.write_text(json.dumps(payload))


def test_compare_cifar_runs_reports_paired_delta(tmp_path: Path) -> None:
    baseline_dir = tmp_path / "baseline"
    anisotropic_dir = tmp_path / "anisotropic"
    baseline_dir.mkdir()
    anisotropic_dir.mkdir()

    write_summary(baseline_dir / "seed0.json", seed=0, test_accuracy=0.47)
    write_summary(baseline_dir / "seed1.json", seed=1, test_accuracy=0.45)
    write_summary(anisotropic_dir / "seed0.json", seed=0, test_accuracy=0.48)
    write_summary(anisotropic_dir / "seed1.json", seed=1, test_accuracy=0.46)

    script = Path(__file__).resolve().parents[1] / "experiments" / "compare_cifar_runs.py"
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--baseline-glob",
            "baseline/*.json",
            "--anisotropic-glob",
            "anisotropic/*.json",
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )

    assert "seed 0: +0.0100" in result.stdout
    assert "seed 1: +0.0100" in result.stdout
    assert "mean_delta=+0.0100" in result.stdout
