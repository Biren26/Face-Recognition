# DriveSafe AI — ML

Dataset preparation, model training, evaluation and reusable inference code for
DriveSafe AI. This project is separate from `backend/`; the backend will import
the inference code from here in Phase 6 instead of duplicating it.

Implemented so far:

- Dataset tooling: download, inspection, cleaning, subject-level splitting and
  preprocessing, applied to the MRL Eye Dataset.
- The eye-state model (open / closed): training, evaluation, export and
  inference.

## Layout

```
ml/
  paths.py                    Where datasets and artifacts live (overridable)
  config.py                   Loads a dataset config from configs/*.toml
  environment.py              Python, library and GPU report
  configs/
    mrl_eye.toml              Dataset source, preprocessing and split settings
    eye_state_cnn.toml        Model, training and augmentation settings
  datasets/
    download.py               Resumable download, checksum, extraction
    mrl_eye.py                MRL annotation format and file-name parser
    processed.py              Loader for a processed dataset
    inspection/               Image scan, duplicate detection, summaries, figures
    preprocessing/            Cleaning, group split, resize/pack, pipeline
  models/eye_state/cnn.py     The network architecture
  training/                   Settings, PyTorch dataset and loaders, training loop
  evaluation/                 Metrics and figures
  inference/eye_state.py      Model export and the predictor used for inference
  notebooks/                  Colab notebook
  scripts/                    Command-line entry points (run with python -m)
  tests/                      Pytest suite on small synthetic data
```

Data and outputs live outside this folder and are git-ignored:

```
datasets/raw/            original downloads, never modified
datasets/processed/      arrays and manifests built from raw data
artifacts/checkpoints/   training runs (resumable)
artifacts/exported/      models ready for inference
artifacts/reports/       inspection and evaluation reports with figures
```

## Local setup (Linux)

All commands run from the **repository root**, not from `ml/`.

```bash
python3 -m venv ~/.venvs/drivesafe-ml
source ~/.venvs/drivesafe-ml/bin/activate
pip install -r ml/requirements-dev.txt
```

The virtual environment is kept in the home directory because the project is on
a shared NTFS drive (same reason as for the backend).

### PyTorch and the GPU

PyTorch is needed for training and inference; the dataset tools work without
it. Choose the build that matches the machine *before* installing:

1. Run `nvidia-smi`. The header shows the driver version and the highest CUDA
   version that driver supports ("CUDA Version").
2. The PyTorch build's CUDA version must not be higher than that.
3. Install the matching build, then verify.

On the development laptop (GeForce RTX 2050, 4 GB, driver 595.112, CUDA 13.2)
the default Linux wheels match:

```bash
pip install -r ml/requirements-torch.txt     # about 3 GB
python -m ml.scripts.check_environment
```

Expected last lines on that machine:

```
  torch         2.16.0
  torchvision   0.29.2
Device        : cuda - NVIDIA GeForce RTX 2050 (3.68 GB), CUDA 13.2, cuDNN 92801
```

If it prints `Device : cpu`, PyTorch cannot use the GPU: the driver is older
than the build's CUDA version, or a CPU-only build was installed. Code must
still run in that case, only slower.

## Prepare the MRL Eye Dataset

```bash
python -m ml.scripts.download_mrl_eye   # 342 MB; verifies SHA-256; extracts 84,898 images
python -m ml.scripts.inspect_mrl_eye    # read-only report: artifacts/reports/mrl_eye/inspection/
python -m ml.scripts.prepare_mrl_eye    # builds datasets/processed/mrl_eye/
```

On the development laptop these take about 13 minutes (slow server), 20 seconds
and 40 seconds. Each script can be run again safely; the download resumes if it
was interrupted.

Findings, decisions, the subject split and the file formats are documented in
[docs/datasets/mrl_eye.md](../docs/datasets/mrl_eye.md).

### How the pieces connect

```
configs/mrl_eye.toml ──> config.py ──> every script
download_mrl_eye:  datasets/download.py ──> datasets/raw/mrl_eye/
inspect_mrl_eye:   mrl_eye.read_annotations ──> inspection/images.scan_images
                   ──> inspection/summary + figures ──> artifacts/reports/
prepare_mrl_eye:   mrl_eye.read_annotations ──> preprocessing/pipeline:
                   scan_images ──> cleaning ──> splitting ──> images.pack_images
                   ──> datasets/processed/mrl_eye/ ──> processed.load_processed
```

`preprocessing/images.to_model_array` is the single definition of the image
transform (grayscale, 64 x 64). Inference code must call the same function.

## Train the eye-state model

```bash
python -m ml.scripts.train_eye_state        # about 3 minutes on the RTX 2050
python -m ml.scripts.evaluate_eye_state     # metrics, figures, exported model
python -m ml.scripts.predict_eye_state path/to/eye_crop.png
```

- Settings are in `configs/eye_state_cnn.toml`. `--epochs`, `--batch-size` and
  `--num-workers` override them for one run.
- The device is chosen automatically: the GPU if PyTorch can use one, otherwise
  the CPU. Force one with `--device cpu` or `--device cuda`.
- A run is stored under its name (default `eye_state_cnn-local`, or
  `eye_state_cnn-colab` on Colab). Use `--run-name` for another experiment.
- Training saves a checkpoint after every epoch. After an interruption (Ctrl+C,
  power loss, Colab disconnect) add `--resume` to continue.
- `--epochs 2 --limit 4000 --run-name trial` is a quick end-to-end trial.
- The first epoch is slower (about 20 to 40 s) because the data-loading
  processes start up; later epochs take about 7 s.

The architecture, the training process, the results and the limitations are
explained in [docs/models/eye_state_cnn.md](../docs/models/eye_state_cnn.md).

```
configs/eye_state_cnn.toml ──> training/config.py
train_eye_state:    datasets/processed.load_processed ──> training/data (Dataset, DataLoader)
                    ──> models/eye_state/cnn ──> training/trainer ──> artifacts/checkpoints/
evaluate_eye_state: best checkpoint ──> evaluation/metrics + figures ──> artifacts/reports/
                    ──> inference/eye_state.export ──> artifacts/exported/
predict_eye_state:  inference/eye_state.EyeStatePredictor ──> preprocessing/images.to_model_array
```

## Tests

```bash
python -m pytest ml
```

The tests build a small synthetic dataset in a temporary folder and train a tiny
model on the CPU in a few seconds. They need neither the MRL download nor
network access. Without PyTorch the training tests are skipped.

## Changing paths

Nothing in the code hardcodes a machine-specific path. Two environment variables
move the data folders:

| Variable | Default | Contains |
| --- | --- | --- |
| `DRIVESAFE_DATASETS_DIR` | `<repo>/datasets` | `raw/`, `processed/` |
| `DRIVESAFE_ARTIFACTS_DIR` | `<repo>/artifacts` | `reports/`, later `checkpoints/`, `exported/` |

## Google Colab

**Status: not yet run on Colab.** The notebook calls the same scripts as the
local workflow. Its steps were rehearsed locally (separate data and output
folders, no raw images), but Colab itself has not been tried.

Colab is for training runs that need more GPU than the laptop. It is never
required for inference.

1. Upload the local folder `datasets/processed/mrl_eye/` (four files, 354 MB) to
   Google Drive as `MyDrive/drivesafe/datasets/processed/mrl_eye/`. Training on
   the same files is what makes local and Colab results comparable.
2. Open [`notebooks/eye_state_colab.ipynb`](notebooks/eye_state_colab.ipynb) in
   Colab (`File > Open notebook > GitHub`), choose a GPU runtime and run all
   cells.
3. To compare, copy `artifacts/checkpoints/eye_state/eye_state_cnn-local/run.json`
   and `artifacts/reports/eye_state/eye_state_cnn-local/metrics.json` to the same
   paths under `MyDrive/drivesafe/artifacts/` and run the notebook's last cell:

   ```bash
   python -m ml.scripts.compare_eye_state_runs eye_state_cnn-local eye_state_cnn-colab
   ```

What differs from the local workflow:

| | Local | Colab |
| --- | --- | --- |
| Packages | `pip install -r ml/requirements-dev.txt -r ml/requirements-torch.txt` | Preinstalled; install nothing |
| Dataset | `datasets/` in the repository | Copied from Drive to the runtime disk (`DRIVESAFE_DATASETS_DIR`) |
| Outputs | `artifacts/` in the repository | Google Drive (`DRIVESAFE_ARTIFACTS_DIR`), so they survive the session |
| Run name | `eye_state_cnn-local` | `eye_state_cnn-colab` |
| Interruptions | `--resume` | Run all cells again; the notebook adds `--resume` |
| Inference check on raw files | Yes | Skipped unless the raw dataset is downloaded there |

Notes:

- The code needs Python 3.11 or newer and uses whatever library versions Colab
  provides, so numbers can differ slightly from the local run. Two local runs
  with the same seed were bit-identical; that is the yardstick for "slightly".
- Credentials are never stored in the notebook. For a private repository,
  upload the `ml/` folder instead of cloning.
- The notebook prints the checksum of `images.npy`. If it differs from the
  local `metadata.json`, the runs used different data and must not be compared.

## Common errors

| Message | Cause and fix |
| --- | --- |
| `ModuleNotFoundError: No module named 'ml'` | The command was run from inside `ml/`. Run it from the repository root. |
| `Raw images not found at ...` | Run `python -m ml.scripts.download_mrl_eye` first, or `DRIVESAFE_DATASETS_DIR` points to the wrong folder. |
| `Checksum mismatch for mrlEyes_2018_01.zip` | The download is damaged or the publisher changed the file. Delete it and download again; if it still differs, inspect the new file before updating the checksum in the config. |
| `Download incomplete` or a network error | Run the download script again; it resumes from the `.part` file. |
| `N image(s) cannot be read` | Raw files are damaged. Re-extract, or list the paths under `[preprocessing] exclude` in the config. |
| `No assignment gave every split at least N group(s)` | `min_groups` is too high for the requested split sizes. Lower it or change the fractions. |
| `Run '...' already exists` | A run with this name has checkpoints. Add `--resume` to continue, `--overwrite` to replace it, or pick another `--run-name`. |
| `The settings differ from the ones this run was started with` | `--resume` was combined with different settings. Use the original settings or start a new run name. |
| `The processed dataset differs from the one this model was trained on` | The dataset was rebuilt after training. Retrain, or restore the dataset the run used. |
| `ModuleNotFoundError: No module named 'torch'` | PyTorch is not installed. See "PyTorch and the GPU" above. |
| `CUDA was requested but PyTorch cannot use a GPU` | See "PyTorch and the GPU" above, or use `--device cpu`. |
| `CUDA out of memory` | Lower `--batch-size` (for example 128). |
