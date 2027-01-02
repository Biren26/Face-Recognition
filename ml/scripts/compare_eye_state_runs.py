"""Compare evaluated eye-state runs side by side, for example local against Colab.

Run from the repository root (each run must have been evaluated first):

    python -m ml.scripts.compare_eye_state_runs eye_state_cnn-local eye_state_cnn-colab
"""

import argparse
import json

from ml import paths


def load_run(run_name: str) -> dict:
    artifacts = paths.artifacts_dir()
    metrics_file = artifacts / "reports" / "eye_state" / run_name / "metrics.json"
    run_file = artifacts / "checkpoints" / "eye_state" / run_name / "run.json"
    if not metrics_file.exists() or not run_file.exists():
        raise SystemExit(
            f"Run '{run_name}' is missing {metrics_file.name} or {run_file.name}. "
            f"Run: python -m ml.scripts.evaluate_eye_state --run-name {run_name}"
        )
    metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
    run = json.loads(run_file.read_text(encoding="utf-8"))
    torch = run["environment"]["torch"]
    epochs = run["summary"]["epochs_run"]
    return {
        "device": torch.get("gpu_name", "CPU") if run["device"] == "cuda" else "CPU",
        "torch": torch["version"],
        "mixed precision": "yes" if run["mixed_precision"] else "no",
        "dataset checksum": run["dataset"]["images_sha256"][:12],
        "batch size": run["config"]["training"]["batch_size"],
        "epochs run": epochs,
        "best epoch": metrics["epoch"],
        "training time": f"{run['summary']['training_seconds']:.0f} s",
        "time per epoch": f"{run['summary']['training_seconds'] / epochs:.1f} s",
        "val accuracy": f"{metrics['val']['accuracy']:.4f}",
        "val macro-F1": f"{metrics['val']['macro_f1']:.4f}",
        "test accuracy": f"{metrics['test']['accuracy']:.4f}",
        "test macro-F1": f"{metrics['test']['macro_f1']:.4f}",
        "test closed recall": f"{metrics['test']['per_class']['closed']['recall']:.4f}",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", help="run names to compare")
    arguments = parser.parse_args()

    runs = {name: load_run(name) for name in arguments.runs}
    width = max(24, *(len(name) + 2 for name in runs))
    print(f"{'':<20}" + "".join(f"{name:>{width}}" for name in runs))
    for field in next(iter(runs.values())):
        print(f"{field:<20}" + "".join(f"{str(run[field]):>{width}}" for run in runs.values()))

    if len({run["dataset checksum"] for run in runs.values()}) > 1:
        print("\nWarning: the runs used different processed datasets, so their scores are not comparable.")


if __name__ == "__main__":
    main()
