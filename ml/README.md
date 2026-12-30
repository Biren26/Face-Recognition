# DriveSafe AI — ML

Dataset preparation, model training, evaluation and reusable inference code for
DriveSafe AI. This project is separate from `backend/`; the backend will import
the inference code from here in Phase 6 instead of duplicating it.

Phase 2 provides dataset tooling only: download, inspection, cleaning,
subject-level splitting and preprocessing, applied to the MRL Eye Dataset.
No model has been trained yet.

## Layout

```
ml/
  paths.py                    Where datasets and artifacts live (overridable)
  config.py                   Loads a dataset config from configs/*.toml
  environment.py              Python, library and GPU report
  configs/mrl_eye.toml        Source, preprocessing and split settings
  datasets/
    download.py               Resumable download, checksum, extraction
    mrl_eye.py                MRL annotation format and file-name parser
    processed.py              Loader for a processed dataset
    inspection/               Image scan, duplicate detection, summaries, figures
    preprocessing/            Cleaning, group split, resize/pack, pipeline
  scripts/                    Command-line entry points (run with python -m)
  tests/                      Pytest suite on small synthetic data
```

`models/`, `training/`, `evaluation/`, `inference/` and `notebooks/` are added
in Phase 3 when they have content.

Data and outputs live outside this folder and are git-ignored:

```
datasets/raw/         original downloads, never modified
datasets/processed/   arrays and manifests built from raw data
artifacts/reports/    inspection reports and figures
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

PyTorch is needed from Phase 3. Choose the build that matches the machine
*before* installing:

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

## Tests

```bash
python -m pytest ml
```

The tests build a small synthetic dataset in a temporary folder. They need
neither the MRL download nor PyTorch nor network access.

## Changing paths

Nothing in the code hardcodes a machine-specific path. Two environment variables
move the data folders:

| Variable | Default | Contains |
| --- | --- | --- |
| `DRIVESAFE_DATASETS_DIR` | `<repo>/datasets` | `raw/`, `processed/` |
| `DRIVESAFE_ARTIFACTS_DIR` | `<repo>/artifacts` | `reports/`, later `checkpoints/`, `exported/` |

## Google Colab

**Status: not yet run on Colab.** The steps below follow from how the code is
built and were checked locally only as far as possible; they will be exercised
in Phase 3.

Colab is used for training runs that need more GPU than the laptop. It is never
required for inference.

1. **Get the code.** The repository must be pushed to GitHub first.

   ```python
   !git clone https://github.com/Biren26/Face-Recognition.git
   %cd Face-Recognition
   ```

   For a private repository, enter a token interactively (`getpass`) or upload
   the `ml/` folder instead. Never write a token into a notebook.

2. **Do not install `requirements.txt` or `requirements-torch.txt`.** Colab ships
   NumPy, pandas, Pillow, Matplotlib, scikit-learn and a PyTorch build matched to
   its GPUs; replacing them is slow and can break the runtime. The code needs
   Python 3.11 or newer.

3. **Get the processed dataset.** Recommended: upload the local
   `datasets/processed/mrl_eye/` folder (four files, 354 MB) to Google Drive, for
   example to `MyDrive/drivesafe/datasets/processed/mrl_eye/`, so Colab trains on
   exactly the same data. Alternatively run the three preparation scripts on
   Colab and compare the `images.npy` checksum in `metadata.json` with the local
   one.

4. **Point the code at the data.** Reading a memory-mapped file from Drive is
   slow, so copy the dataset to the runtime's local disk and keep only the
   outputs on Drive:

   ```python
   import os
   from google.colab import drive

   drive.mount("/content/drive")          # optional: skip to use local disk only
   DRIVE = "/content/drive/MyDrive/drivesafe"

   !mkdir -p /content/datasets/processed
   !cp -r "$DRIVE/datasets/processed/mrl_eye" /content/datasets/processed/

   os.environ["DRIVESAFE_DATASETS_DIR"] = "/content/datasets"
   os.environ["DRIVESAFE_ARTIFACTS_DIR"] = f"{DRIVE}/artifacts"
   ```

5. **Verify.**

   ```python
   !python -m ml.scripts.check_environment

   from ml.config import load_dataset_config
   from ml.datasets.processed import load_processed

   dataset = load_processed(load_dataset_config("mrl_eye").processed_dir, verify_checksums=True)
   print(dataset.images.shape, dataset.metadata["split"]["summary"]["train"]["images"])
   ```

   `verify_checksums=True` raises an error if a file was damaged during upload.

## Common errors

| Message | Cause and fix |
| --- | --- |
| `ModuleNotFoundError: No module named 'ml'` | The command was run from inside `ml/`. Run it from the repository root. |
| `Raw images not found at ...` | Run `python -m ml.scripts.download_mrl_eye` first, or `DRIVESAFE_DATASETS_DIR` points to the wrong folder. |
| `Checksum mismatch for mrlEyes_2018_01.zip` | The download is damaged or the publisher changed the file. Delete it and download again; if it still differs, inspect the new file before updating the checksum in the config. |
| `Download incomplete` or a network error | Run the download script again; it resumes from the `.part` file. |
| `N image(s) cannot be read` | Raw files are damaged. Re-extract, or list the paths under `[preprocessing] exclude` in the config. |
| `No assignment gave every split at least N group(s)` | `min_groups` is too high for the requested split sizes. Lower it or change the fractions. |
