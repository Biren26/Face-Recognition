# MRL Eye Dataset

Dataset card for the eye-state model (open / closed). Every number below was
measured on the downloaded archive with `python -m ml.scripts.inspect_mrl_eye`
and `python -m ml.scripts.prepare_mrl_eye` on 2026-12-30. The eye-state model
trained on this data is described in [eye_state_cnn.md](../models/eye_state_cnn.md).

## Source and terms of use

| | |
| --- | --- |
| Name | MRL Eye Dataset, release `mrlEyes_2018_01` |
| Publisher | Media Research Lab, VSB - Technical University of Ostrava |
| Page | <http://mrl.cs.vsb.cz/eyedataset> |
| Archive | <https://mrl.cs.vsb.cz/data/eyedataset/mrlEyes_2018_01.zip> (341,866,898 bytes) |
| SHA-256 | `17ff89928005cb6e63a53fe020e419060279ff59e57555cfa49693fc1865fdfc` |
| Citation | R. Fusek, "Pupil localization using geodesic distance", LNCS 11241, pp. 433-444, 2018. doi:10.1007/978-3-030-03801-4_38 |

**Licence.** The page states that the dataset "is publically available" and names
a contact person, but neither the page nor the archive contains a licence text.
This project therefore uses it for education and research only, cites the paper,
and does not redistribute it: the images, the processed arrays and the report
figures are all git-ignored. Clarify the terms with the authors before any other
use.

**Privacy.** The images are close-up eye regions of 37 people. They stay on the
local disk (or a private Google Drive folder) and are never committed.

## Structure

```
mrlEyes_2018_01/
  annotation.txt        description of the file-name fields
  stats_2018_01.ods     spreadsheet with the authors' statistics
  s0001/ ... s0037/     one folder per subject, 84,898 PNG files in total
```

There is no label file. The annotations are the eight underscore-separated
fields of each file name:

| Position | Field | Values |
| --- | --- | --- |
| 1 | subject ID | `s0001` to `s0037` (also the folder name) |
| 2 | image number | restarts at 1 for every subject |
| 3 | gender | 0 male, 1 female |
| 4 | glasses | 0 no, 1 yes |
| 5 | **eye state** | **0 closed, 1 open** |
| 6 | reflections | 0 none, 1 low, 2 high |
| 7 | lighting | 0 bad, 1 good |
| 8 | sensor | 01 RealSense SR300, 02 IDS Imaging, 03 Aptina |

Example: `s0001_00001_0_0_0_0_0_01.png` is subject 1, image 1, male, no glasses,
**closed**, no reflections, bad lighting, RealSense.

The class mapping `0 = closed, 1 = open` is confirmed by both the dataset page
and `annotation.txt`. Two details differ from what the documentation suggests:
the example in `annotation.txt` shows a 3-digit subject ID (`s001`) while the
files use 4 digits, and an image number is unique only within its subject.

## Inspection results

| Check | Result |
| --- | --- |
| PNG files | 84,898 (matches the dataset page) |
| File names following the format | 84,898 of 84,898 |
| Unreadable or truncated files | 0 |
| Pixel format | all 8-bit grayscale (`L`) |
| Shape | all square; side 52 to 299 px, median 87 px |
| Closed / open | 41,946 / 42,952 (49.4% / 50.6%) |
| Subjects | 37; 382 to 10,257 images each, median 1,114 |
| Pixel-identical images | 38 pairs, each within one subject |

| Attribute | Value | Images | Share open |
| --- | --- | ---: | ---: |
| Sensor | RealSense SR300 | 70,142 | 41.6% |
| | IDS Imaging | 11,992 | 95.2% |
| | Aptina | 2,764 | 86.4% |
| Glasses | no | 60,897 | 54.5% |
| | yes | 24,001 | 40.6% |
| Lighting | bad | 53,630 | 44.2% |
| | good | 31,268 | 61.5% |
| Gender | male | 63,173 | 51.6% |
| | female | 21,725 | 47.6% |

### What this means for training

1. **The label depends strongly on the person.** 9 of the 37 subjects show a
   single eye state in more than 95% of their images (`s0004` and `s0008` have
   no open-eye image at all). If images were split at random, a model could score
   well by recognising the person. The split is therefore made by subject.
2. **The label depends on the camera.** IDS images are 95% open and Aptina
   images 86% open, against 42% for RealSense. A model can partly guess the
   label from the camera's look. Report accuracy per sensor, not only overall.
3. **The classes are balanced overall** (49.4% / 50.6%), so plain accuracy is a
   meaningful first metric and no class weighting is required.
4. **33 of the 38 duplicate pairs carry both labels**: the same picture appears
   once as closed and once as open (27 of them in subject `s0013`; the ones
   reviewed by eye were dark or half-closed eyes, several behind glasses).
   These are annotation errors or genuinely ambiguous frames.
5. **The data counts 5 female subjects** (`s0016`, `s0017`, `s0031`, `s0036`,
   `s0037`), while the dataset page states 4 women and 33 men.
6. **These are near-infrared images.** A laptop or phone webcam produces visible
   light RGB images with different skin contrast, iris appearance and noise.
   Good results on this dataset do not guarantee good results on a webcam. This
   has not been measured yet: it needs eye crops from a real webcam, which exist
   only once face-landmark cropping is built (Phase 4). Consent-based RGB data
   may be needed.

## Preprocessing

Configured in [`ml/configs/mrl_eye.toml`](../../ml/configs/mrl_eye.toml). Raw
files are only read.

| Step | Decision | Reason |
| --- | --- | --- |
| Validation | Stop if any file is unreadable or misnamed | No silent data loss; exclusions must be listed in the config |
| Duplicates | Keep one copy of 5 consistent pairs; drop both copies of 33 conflicting pairs | One picture cannot be both classes, and the correct label is unknown |
| Colour | 8-bit grayscale | The source is single-channel already |
| Size | 64 x 64, Pillow bilinear filter | Close to the median source size; only 4.4% of images are enlarged; small enough for a 4 GB GPU |
| Storage | One `uint8` array, memory-mapped | 347 MB instead of 84,827 files; batches load in milliseconds; one file to copy to Colab |
| Normalisation | mean 0.348360, std 0.140876 on the 0-1 scale | Computed on the training split only, so nothing leaks from validation or test |

Result: 84,827 images kept, 71 excluded (66 `label_conflict`, 5 `duplicate`),
all listed in `excluded.csv`.

## Split

By subject, with seed 42. Among 200,000 random subject assignments the script
keeps the one closest to 70 / 15 / 15% of the images whose eye-state, sensor,
gender and glasses mix is closest to the whole dataset, with at least 6
subjects per split.

| Split | Subjects | Images | Share | Closed | Open | Open % | Glasses | Strong reflections | Female |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 20 | 59,402 | 70.0% | 29,420 | 29,982 | 50.5% | 27.9% | 13.8% | 30.9% |
| val | 6 | 13,280 | 15.7% | 6,706 | 6,574 | 49.5% | 29.1% | 16.8% | 12.4% |
| test | 11 | 12,145 | 14.3% | 5,785 | 6,360 | 52.4% | 29.1% | 18.7% | 14.3% |

| Split | RealSense | IDS | Aptina |
| --- | ---: | ---: | ---: |
| train | 49,863 | 8,418 | 1,121 |
| val | 9,801 | 1,836 | 1,643 |
| test | 10,407 | 1,738 | 0 |

- train: `s0004 s0006 s0007 s0010 s0011 s0013 s0014 s0015 s0016 s0018 s0019 s0020 s0023 s0025 s0026 s0029 s0032 s0035 s0036 s0037`
- val: `s0003 s0012 s0017 s0024 s0028 s0034`
- test: `s0001 s0002 s0005 s0008 s0009 s0021 s0022 s0027 s0030 s0031 s0033`

### Why glasses are balanced

The first version of this split balanced eye state, sensor and gender only.
Validation then held 8.3% images with glasses and 3.3% with strong reflections,
against 33.4% and 18.6% in training. The first model scored 99.1% on that
validation set but 94.4% on its test set, and most test errors were eyes behind
glasses. Validation chooses the best epoch, so it must contain the hard cases
in the same proportion as the data the model will meet. The split was rebuilt
with glasses added before any model setting was tuned; scores from the first
split are not comparable with later ones.

### Limitations of this split

- One subject, `s0012`, provides 66% of the validation images, because the five
  largest subjects hold almost half of the dataset. Validation scores mostly
  describe that person.
- Aptina images exist for two subjects only (`s0014` in training, `s0012` in
  validation), so that sensor is not in the test split.
- IDS images in validation and test come from 2 and 1 subjects and are 86 to
  93% open, so per-sensor results for IDS rest on very few people.
- Validation and test each contain one woman.
- With 37 people in total, test results describe 11 individuals. Treat small
  differences between models as noise.

## Processed files

Written to `datasets/processed/mrl_eye/` (git-ignored):

| File | Content |
| --- | --- |
| `images.npy` | `uint8` array `(84827, 64, 64)`; row `i` is manifest row `i` |
| `manifest.csv` | `row`, `path`, the eight annotations, original `width` / `height`, `split` |
| `excluded.csv` | `path` and `reason` for every image left out |
| `metadata.json` | settings, checksums, split summary, normalisation statistics, library versions |

```python
from ml.config import load_dataset_config
from ml.datasets.processed import load_processed

dataset = load_processed(load_dataset_config("mrl_eye").processed_dir)
rows = dataset.rows("train")                      # indices of the training images
labels = dataset.manifest.loc[rows, "eye_state"]  # 0 = closed, 1 = open
batch = dataset.images[rows[:256]]                # only these rows are read from disk
```

## Reproduce

From the repository root, with the `ml` environment active:

```bash
python -m ml.scripts.download_mrl_eye   # download, verify checksum, extract
python -m ml.scripts.inspect_mrl_eye    # report in artifacts/reports/mrl_eye/inspection/
python -m ml.scripts.prepare_mrl_eye    # processed dataset in datasets/processed/mrl_eye/
```

Running the preparation twice on this machine produced byte-identical
`images.npy` and `manifest.csv`
(`images.npy` SHA-256 is recorded in `metadata.json`).
