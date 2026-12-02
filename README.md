# ResShift-CXR — Chest X-ray AI under low resolution

**Question:** How much accuracy does a pneumonia classifier lose as chest
X-ray resolution drops, and can training on mixed resolutions get it back?

**Headline result:** <!-- HEADLINE --> _(filled in from the measured results below)_

Medical images often arrive at lower quality than a model was trained on:
phone photos of scans, compressed uploads, older equipment. This repo measures
how much a chest X-ray pneumonia classifier degrades when image resolution
drops, and tests one fix — **resolution augmentation** during training.

> ⚠️ **Not a clinical tool.** This is a small research demonstration on a
> single public dataset of pediatric patients. See [Limitations](#limitations).

---

## What it does

1. Trains a classifier (**ResNet-18**, pretrained on ImageNet) on
   **PneumoniaMNIST** chest X-rays at 128×128 to label each image *normal* or
   *pneumonia*.
2. Tests that model on the same test images downsampled to **64, 32 and 28 px**
   and scaled back up to 128, recording **AUC** and **accuracy** at each level.
3. Trains a second model with **resolution augmentation**: each training image
   is randomly downsampled before being shown to the model.
4. Compares both models at every resolution in one table and one chart.
5. Draws **Grad-CAM** heatmaps for a few test cases at high and low resolution,
   showing where each model looks and whether its attention drifts off the
   lungs as quality drops.

AUC is the headline metric because the classes are imbalanced (the test split
is ~63% pneumonia).

---

## Reproduce it in three commands

```bash
pip install -r requirements.txt   # setup (see note below for CPU-only torch)
python train.py                   # trains baseline + augmented -> weights/
python evaluate.py                # -> results/results.csv, auc_vs_resolution.png
python gradcam.py                 # -> results/gradcam_grid.png
```

The dataset downloads automatically on first run. Random seeds are fixed
(`seed=42`), and the results CSV and figures are committed so the reported
numbers can be checked without retraining. Trained weights (~45 MB each) are
written to `weights/` by `train.py` but kept out of version control since they
regenerate from the fixed seed. Runs in minutes on a Google Colab free GPU; a
few tens of minutes on CPU.

> **CPU-only install:** install the CPU torch build first with
> `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`,
> then `pip install -r requirements.txt`.

---

## Results

<!-- RESULTS_TABLE -->

![AUC vs resolution](results/auc_vs_resolution.png)

Full numbers: [`results/results.csv`](results/results.csv).

### Grad-CAM: where each model looks

![Grad-CAM grid](results/gradcam_grid.png)

Each row is one test case. Left to right: the full-resolution input, the
baseline model's Grad-CAM at 128 px, the baseline at 28 px, and the
resolution-augmented model at 28 px. <!-- GRADCAM_NOTE -->

---

## How it works

| File | Role |
|---|---|
| `common.py` | Seeding, the resolution-degradation transform, PneumoniaMNIST dataset wrappers, the ResNet-18 builder, and metrics. |
| `train.py` | Trains the baseline and resolution-augmented models; selects each by best validation AUC. |
| `evaluate.py` | Evaluates both models at every resolution; writes the CSV, table, and chart. |
| `gradcam.py` | Produces the Grad-CAM grid. |

**Degradation.** A resolution of *r* means each image is bilinearly
downsampled to *r×r* and then scaled back to 128×128, so the model's input
shape never changes — only the information content does.

**Fair comparison.** The baseline and augmented models share the same
pretrained initialization, data ordering, horizontal-flip augmentation,
optimizer, and schedule. The *only* difference is that the augmented model sees
each training image at a randomly chosen resolution
(from {128, 96, 64, 48, 32, 28}). Class imbalance is handled with a
`pos_weight`ed binary cross-entropy loss.

**Data.** PneumoniaMNIST from [MedMNIST v2](https://medmnist.com/) (size 128),
~5,900 pediatric chest X-rays with official train/val/test splits. Only the
official splits are used, and nothing is tuned on the test set.

---

## Limitations

- **Small images.** 128×128 is far below the resolution of a real chest
  radiograph; findings here may not transfer to full-resolution clinical
  images.
- **One dataset, pediatric only.** PneumoniaMNIST is a single source of
  pediatric patients (Guangzhou Women and Children's Medical Center). Results
  may not generalize to adults, other equipment, or other institutions.
- **Downsampling is a simulation.** Bilinear downsample-then-upsample is a
  crude stand-in for real-world quality loss (sensor noise, JPEG artifacts,
  motion blur, photographing a lightbox). Real degradation is messier.
- **Not a clinical tool.** This is an educational/research demonstration, not a
  diagnostic device, and must not be used for medical decisions.
- **Single run.** Headline numbers come from one seed; see the stretch goals
  below for how to quantify noise.

### Possible extensions
- Add a super-resolution step before classification and compare it with
  augmentation.
- Repeat each run with 3 seeds and report the spread, so the gap between models
  isn't just noise.

---

## Data & license

PneumoniaMNIST is part of [MedMNIST v2](https://medmnist.com/) (Yang et al.,
2023), released under CC BY 4.0, derived from the chest X-ray dataset of
Kermany et al. (2018). Please cite MedMNIST if you use this.
