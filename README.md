# ResShift-CXR — Chest X-ray AI under low resolution

**Question:** How much accuracy does a pneumonia classifier lose as chest
X-ray resolution drops, and can training on mixed resolutions get it back?

**Headline result:** As test images drop from 128 px to 28 px, the baseline's
AUC falls from **0.98 → 0.93** and its accuracy collapses from **0.91 → 0.64**;
a model trained with resolution augmentation holds **AUC 0.97** and
**accuracy 0.87** at 28 px — recovering almost all of the lost performance.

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

Both models are trained once with a fixed seed and evaluated on the official
PneumoniaMNIST **test** split at each resolution.

### Test AUC by resolution (headline metric)

| Model | 128px | 64px | 32px | 28px |
|---|---|---|---|---|
| Baseline | 0.984 | 0.980 | 0.942 | 0.926 |
| Resolution-augmented | 0.979 | 0.978 | 0.977 | 0.973 |

### Test accuracy by resolution

| Model | 128px | 64px | 32px | 28px |
|---|---|---|---|---|
| Baseline | 0.909 | 0.782 | 0.643 | 0.636 |
| Resolution-augmented | 0.907 | 0.864 | 0.877 | 0.870 |

The baseline degrades gracefully in AUC down to 64 px but falls off sharply
below it, and its **accuracy** collapses much earlier — by 32 px it is barely
above the 62.5% rate of always predicting "pneumonia," because low-resolution
inputs push its probabilities past the 0.5 threshold. Resolution augmentation
keeps both AUC and accuracy almost flat across every resolution, at a small
(~0.005 AUC) cost at full resolution.

![AUC vs resolution](results/auc_vs_resolution.png)

Full numbers: [`results/results.csv`](results/results.csv).

### Grad-CAM: where each model looks

![Grad-CAM grid](results/gradcam_grid.png)

Each row is one test case. Left to right: the full-resolution input, the
baseline model's Grad-CAM at 128 px, the baseline at 28 px, and the
resolution-augmented model at 28 px. At 128 px the baseline attends to the
central lung fields; at 28 px its attention drifts to image borders and
edges. In the bottom (normal) case this drift flips the baseline to a
confident false positive (P = 0.96) while fixating on a border artifact,
whereas the resolution-augmented model keeps its attention on the lungs and
stays correct (P = 0.00).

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
