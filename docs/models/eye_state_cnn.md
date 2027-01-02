# Eye-state CNN

Model card for the first DriveSafe AI model: a small convolutional network that
classifies one eye crop as **closed** or **open**. All numbers were measured on
2026-12-30 with the run `eye_state_cnn-local` (GeForce RTX 2050, PyTorch 2.16.0).

This is a baseline for a research prototype, not a validated safety component.

## Summary

| | |
| --- | --- |
| Input | one eye crop, converted to 64 x 64 grayscale |
| Output | probability of `closed` and of `open` |
| Parameters | 97,650 (model file 0.4 MB) |
| Training data | 59,402 infrared images of 20 people ([MRL Eye Dataset](../datasets/mrl_eye.md)) |
| Test accuracy | **94.1%** on 12,145 images of 11 people the model never saw |
| Per-person test accuracy | 70.1% to 99.9%, median 96.4% |
| Speed | about 1.1 ms per image on CPU; training takes 3 minutes on the GPU |
| Not yet measured | accuracy on webcam (visible-light) images |

## How the model works

A digital image is a grid of numbers. A convolutional neural network (CNN) turns
that grid into a decision through a stack of simple, learned operations.

**Convolution.** A 3 x 3 grid of weights (a *filter*) slides over the image. At
every position it multiplies the nine pixels under it by its weights and adds
them up: `output[y, x] = sum(filter[i, j] * image[y + i, x + j])`. A filter
responds strongly where the image matches its pattern, for example a dark-to-
light edge such as an eyelid. The first layer learns 16 such filters, so it
outputs 16 *feature maps*. Later layers apply filters to those maps and so
detect combinations: edges, then curves, then "a dark disc between two lids".

**Batch normalisation.** After each convolution, every feature map is rescaled
to a mean near 0 and spread near 1 using statistics of the current batch. This
keeps the numbers in a stable range and lets training use a larger step size.

**ReLU activation.** `relu(x) = max(0, x)`. Without a non-linear step, any stack
of convolutions would collapse into a single linear filter. ReLU lets the
network represent "this pattern is present" versus "absent".

**Max pooling.** Each 2 x 2 block is replaced by its largest value, halving the
width and height. The network keeps *whether* a pattern occurred and tolerates
small shifts in *where*, and later layers see a larger part of the eye.

**Global average pooling.** After four blocks the image is a 4 x 4 grid with 128
feature maps. Each map is averaged to one number, giving 128 features.

**Dropout and the linear layer.** During training, 30% of those features are
randomly set to zero so the model cannot depend on any single one. A linear
layer then computes one score (*logit*) per class.

**Softmax.** `p(class) = exp(logit_class) / sum(exp(logit_k))` converts the two
logits into probabilities that sum to 1.

| Stage | Output shape | Weights |
| --- | --- | ---: |
| Input | 1 x 64 x 64 | |
| Block 1: conv 3x3, batch norm, ReLU, max pool | 16 x 32 x 32 | 176 |
| Block 2 | 32 x 16 x 16 | 4,672 |
| Block 3 | 64 x 8 x 8 | 18,560 |
| Block 4 | 128 x 4 x 4 | 73,984 |
| Global average pooling | 128 | |
| Dropout 0.3, linear | 2 | 258 |

The code is in [`ml/models/eye_state/cnn.py`](../../ml/models/eye_state/cnn.py).
A small network was chosen on purpose: the task is simple, the training set has
only 20 people (a large network would memorise them), and the backend must
classify two eyes per frame in real time on a CPU.

## How it is trained

Training adjusts the 97,650 weights so that the predictions match the labels.

**Loss.** For one image the cross-entropy loss is `-log(p(true class))`: 0 when
the model is certain and right, large when it is confident and wrong. The loss
of a batch is the average over its images.

**Batches and epochs.** Computing the loss over all 59,402 images for every
update would be slow, so the data is shuffled and processed in *batches* of 256
images: 233 updates per pass. One full pass is an *epoch*; the model trains for
20 epochs.

**Backpropagation and the optimiser.** For each batch PyTorch computes the
gradient: how much the loss changes if each weight is nudged. The AdamW
optimiser then moves every weight a small step against its gradient, with a
step size adapted per weight, and shrinks weights slightly (*weight decay*
0.0001) to discourage over-fitting.

**Learning-rate schedule.** The step size starts at 0.001 and follows a cosine
curve down to zero. Large steps make fast progress early; small steps let the
model settle. The validation curve shows this: it swings between 82% and 93% in
the first five epochs and stays within 97.4% to 98.1% in the last seven.

**Augmentation.** Each training image is randomly flipped, rotated by up to 10
degrees, shifted by up to 8%, scaled by 0.9 to 1.1 and changed in brightness and
contrast by up to 30%. The model never sees exactly the same picture twice,
which helps it generalise from 20 people. Validation and test images are never
augmented.

**Standardisation.** Pixels are converted with `(pixel / 255 - 0.348360) /
0.140876`, the mean and standard deviation of the training images.

**Mixed precision.** On a GPU most arithmetic runs in 16-bit instead of 32-bit
floats, which is faster and uses less memory. It is switched off automatically
on a CPU.

**Model selection.** After every epoch the model is scored on the validation
subjects. The epoch with the highest validation macro-F1 is kept as `best.pt`
(epoch 20 in this run). The test subjects are used once, at the end.

Settings are in [`ml/configs/eye_state_cnn.toml`](../../ml/configs/eye_state_cnn.toml);
the loop is in [`ml/training/trainer.py`](../../ml/training/trainer.py).

## Results

| Split | People | Images | Accuracy | Macro-F1 | Loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| train (augmented, last epoch) | 20 | 59,402 | 98.9% | | 0.033 |
| validation | 6 | 13,280 | 98.1% | 0.981 | 0.060 |
| **test** | 11 | 12,145 | **94.1%** | **0.941** | 0.181 |

Reading the metrics, with `closed` as the class of interest for drowsiness:

- **Precision** 92.0%: of the images the model called closed, 92.0% were closed.
- **Recall** 95.9%: of the truly closed eyes, the model found 95.9%.
- **F1** 0.939: the harmonic mean of the two.

| Test set | Precision | Recall | F1 | Images |
| --- | ---: | ---: | ---: | ---: |
| closed | 92.0% | 95.9% | 0.939 | 5,785 |
| open | 96.1% | 92.4% | 0.942 | 6,360 |

Confusion matrix on the test set (rows are the truth):

| | predicted closed | predicted open |
| --- | ---: | ---: |
| **closed** | 5,547 | 238 |
| **open** | 482 | 5,878 |

The more common mistake is calling an open eye closed (482 images), which in a
drowsiness monitor produces false alarms rather than missed ones.

### Where it fails

| Test images | Count | Accuracy |
| --- | ---: | ---: |
| No glasses | 8,605 | 96.9% |
| Glasses | 3,540 | 87.3% |
| No reflections | 8,902 | 95.7% |
| Low reflections | 970 | 93.0% |
| Strong reflections | 2,273 | 88.2% |
| Bad lighting | 7,891 | 93.4% |
| Good lighting | 4,254 | 95.4% |
| RealSense sensor (10 people) | 10,407 | 93.4% |
| IDS sensor (1 person) | 1,738 | 98.0% |

Accuracy per test subject: `s0021` 70.1%, `s0022` 82.7%, `s0027` 92.5%, `s0030`
93.9%, `s0001` 96.4%, `s0008` 96.4%, `s0009` 96.9%, `s0033` 97.2%, `s0031` 98.0%,
`s0005` 98.4%, `s0002` 99.9%.

- **Glasses with infrared glare are the main weakness.** One subject, `s0021`
  (thick-framed glasses, bright reflection spots over the pupil, bad lighting),
  accounts for 294 of the 720 test errors: the model finds only 66% of that
  person's open eyes.
- **The gap between validation (98.1%) and test (94.1%) is mostly a difference
  between people**, not a sign that training went wrong. Nine of the eleven
  test subjects score above 92%; two pull the average down.
- **Some labels are wrong or ambiguous.** A few "closed" test images that the
  model called open show a visible pupil. The model cannot score 100% here.
- The gender and sensor rows describe a single person each (the only woman in
  the test split is the only IDS subject), so they say nothing general.

### Inference check on original files

1,000 original PNG files of test subjects were classified one at a time through
the exported model on the CPU, exactly as the backend will do it:

| | |
| --- | --- |
| Agreement with the batch evaluation | 100% (largest probability difference 0.0012) |
| Accuracy on these files | 93.6% |
| Time per image on CPU | 1.1 ms |

### Reproducibility

Training twice with the same seed on the same machine produced bit-identical
weights and metrics. Results on another GPU, driver or PyTorch version can
differ slightly.

## Limitations

1. **Infrared only.** Trained and tested on near-infrared images. Accuracy on a
   laptop or phone webcam is unknown and may be much lower.
2. **Few people.** 20 training and 11 test subjects, 32 men and 5 women in the
   whole dataset. The per-person range (70% to 99.9%) shows how much the result
   depends on who is in the test set.
3. **Eye crops must look like the training crops**: a square region containing
   the eye and part of the eyebrow. The cropping step does not exist yet.
4. **Single frames.** The model judges one image. A blink is also "closed".
   Drowsiness is a pattern over time (Phase 5), never one prediction.
5. **No decision threshold was tuned.** The class with the higher probability
   wins. The best trade-off between missed closed eyes and false alarms for
   the fatigue logic is still open.

## What was changed along the way

The first training run used the original Phase 2 split and early stopping. It
scored 99.1% on validation and 94.4% on a different test set. The validation
set turned out to contain very few glasses, so the split was rebuilt (see the
[dataset card](../datasets/mrl_eye.md#why-glasses-are-balanced)) and early
stopping was switched off so the learning-rate schedule completes. No model
setting was tuned against test results. The test images of the current split
were inspected once to explain the errors above; the model was not changed
afterwards.

## Reproduce

From the repository root, with the `ml` environment active and the dataset
prepared:

```bash
python -m ml.scripts.train_eye_state        # artifacts/checkpoints/eye_state/eye_state_cnn-local/
python -m ml.scripts.evaluate_eye_state     # artifacts/reports/... and artifacts/exported/...
python -m ml.scripts.predict_eye_state path/to/eye_crop.png
```

Files written (all git-ignored):

| Location | Files |
| --- | --- |
| `artifacts/checkpoints/eye_state/<run>/` | `last.pt`, `best.pt` (weights, optimiser, schedule, history, settings), `history.json`, `run.json` (settings, dataset checksum, device, library versions) |
| `artifacts/exported/eye_state/<run>/` | `model.pt` (weights only), `model.json` (architecture, class names, preprocessing, training summary, metrics) |
| `artifacts/reports/eye_state/<run>/` | `metrics.json`, `training_curves.png`, `confusion_matrix_val.png`, `confusion_matrix_test.png`, `validation_errors.png` |

Use from Python:

```python
from pathlib import Path
from PIL import Image
from ml.inference.eye_state import EyeStatePredictor

predictor = EyeStatePredictor.load(Path("artifacts/exported/eye_state/eye_state_cnn-local"))
prediction = predictor.predict([Image.open("eye_crop.png")])[0]
print(prediction.label, prediction.confidence)   # for example: closed 0.998
```

## Next steps

- Run the same training on Colab and compare (see `ml/README.md`).
- Measure accuracy on webcam eye crops once cropping exists, and collect
  consent-based RGB examples if it is poor.
- Try glare-like augmentation to help with glasses, judged on validation only.
