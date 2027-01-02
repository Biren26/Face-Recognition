"""Train the eye-state CNN on the processed MRL Eye dataset.

Run from the repository root (after ``python -m ml.scripts.prepare_mrl_eye``):

    python -m ml.scripts.train_eye_state
    python -m ml.scripts.train_eye_state --resume            # continue an interrupted run
    python -m ml.scripts.train_eye_state --epochs 2 --limit 2000 --run-name trial

Settings come from ``ml/configs/eye_state_cnn.toml``. Checkpoints go to
``artifacts/checkpoints/eye_state/<run-name>/``.
"""

import argparse
import logging
import shutil

from ml import paths
from ml.config import load_dataset_config
from ml.datasets.processed import load_processed
from ml.environment import is_colab
from ml.training.config import load_experiment_config
from ml.training.trainer import LAST_CHECKPOINT, resolve_device, train


def default_run_name(config_name: str) -> str:
    return f"{config_name}-{'colab' if is_colab() else 'local'}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="eye_state_cnn", help="config name or path to a .toml file")
    parser.add_argument("--run-name", help="folder name for this run (default: <config>-local or -colab)")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--epochs", type=int, help="override [training] epochs")
    parser.add_argument("--batch-size", type=int, help="override [training] batch_size")
    parser.add_argument("--num-workers", type=int, help="override [training] num_workers")
    parser.add_argument("--limit", type=int, help="use at most this many train and val images (trial runs)")
    parser.add_argument("--resume", action="store_true", help="continue from the run's last checkpoint")
    parser.add_argument("--overwrite", action="store_true", help="delete an existing run with this name first")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")

    config = load_experiment_config(arguments.config).with_training(
        epochs=arguments.epochs, batch_size=arguments.batch_size, num_workers=arguments.num_workers
    )
    dataset_dir = load_dataset_config(config.dataset).processed_dir
    if not dataset_dir.is_dir():
        raise SystemExit(
            f"Processed dataset not found at {dataset_dir}. Run: python -m ml.scripts.prepare_mrl_eye"
        )

    run_name = arguments.run_name or default_run_name(config.name)
    run_dir = paths.artifacts_dir() / "checkpoints" / "eye_state" / run_name
    has_checkpoint = (run_dir / LAST_CHECKPOINT).exists()
    if arguments.resume and not has_checkpoint:
        raise SystemExit(f"Nothing to resume: {run_dir / LAST_CHECKPOINT} does not exist")
    if has_checkpoint and not arguments.resume:
        if not arguments.overwrite:
            raise SystemExit(
                f"Run '{run_name}' already exists. Use --resume to continue it, "
                "--overwrite to replace it, or --run-name to start another one."
            )
        shutil.rmtree(run_dir)

    try:
        summary = train(
            config,
            load_processed(dataset_dir),
            dataset_dir,
            run_dir,
            device=resolve_device(arguments.device),
            resume=arguments.resume,
            limit=arguments.limit,
        )
    except KeyboardInterrupt:
        raise SystemExit(
            f"\nInterrupted. Continue with: python -m ml.scripts.train_eye_state "
            f"--run-name {run_name} --resume (plus the same options as before)"
        ) from None
    except ValueError as error:
        raise SystemExit(str(error)) from error
    print(
        f"\nBest epoch {summary['best_epoch']} of {summary['epochs_run']} run: "
        f"validation macro-F1 {summary['best_val_macro_f1']:.4f}"
        f"{' (stopped early)' if summary['stopped_early'] else ''}, "
        f"{summary['training_seconds']:.0f}s of training"
    )
    print(f"Checkpoints: {run_dir}")
    print(f"Next: python -m ml.scripts.evaluate_eye_state --run-name {run_name}")


if __name__ == "__main__":
    main()
