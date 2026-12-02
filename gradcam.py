"""
ResShift-CXR -- step 3: Grad-CAM heatmaps across resolutions.

Draws Grad-CAM attention maps on the last convolutional block (layer4) of each
ResNet-18, for a handful of test cases, at high and low resolution. This makes
the failure mode visible: does the classifier's attention stay on the lungs as
image quality drops, or drift off them?

Grid layout (one row per test case):
    [ input @128 ] [ baseline CAM @128 ] [ baseline CAM @28 ] [ augmented CAM @28 ]

Output:
    results/gradcam_grid.png

Usage:
    python gradcam.py
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch

import common

LOW_RES = 28  # the most degraded resolution, where attention drift is clearest


class GradCAM:
    """Minimal Grad-CAM for a single target conv layer."""

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.activations = None
        self.gradients = None
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def __call__(self, x: torch.Tensor) -> tuple[np.ndarray, float]:
        """Return (cam[H,W] in [0,1], P(pneumonia)) for a single-image batch."""
        self.model.zero_grad()
        logit = self.model(x).squeeze(1)  # (1,)
        prob = torch.sigmoid(logit).item()
        logit.backward(torch.ones_like(logit))

        # weight each activation channel by its mean gradient, ReLU the sum.
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1,C,1,1)
        cam = torch.relu((weights * self.activations).sum(dim=1)).squeeze(0)  # (h,w)
        cam = cam.cpu().numpy()
        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        else:
            cam = np.zeros_like(cam)
        return cam, prob


def upsample_cam(cam: np.ndarray, size: int = common.IMG_SIZE) -> np.ndarray:
    from PIL import Image
    img = Image.fromarray(np.uint8(cam * 255)).resize((size, size), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


def input_tensor(ds: common.PneumoniaDataset, idx: int, resolution: int,
                 device: torch.device) -> torch.Tensor:
    img = common.degrade_resolution(ds.raw_pil(idx), resolution)
    return common.to_tensor_normalize(img).unsqueeze(0).to(device)


def pick_cases(baseline, ds, device, n_pneumonia=3, n_normal=1):
    """Deterministically pick confidently-correct high-res baseline cases."""
    cam = GradCAM(baseline, baseline.layer4)
    scored = []
    for idx in range(len(ds)):
        x = input_tensor(ds, idx, common.IMG_SIZE, device)
        _, prob = cam(x)
        scored.append((idx, int(ds.labels[idx]), prob))
    pneumonia = sorted([s for s in scored if s[1] == 1], key=lambda s: -s[2])[:n_pneumonia]
    normal = sorted([s for s in scored if s[1] == 0], key=lambda s: s[2])[:n_normal]
    cases = pneumonia + normal
    print("selected test cases (idx, label, baseline P@128):")
    for idx, lbl, prob in cases:
        print(f"  idx={idx:3d}  label={'pneumonia' if lbl else 'normal':9s}  P={prob:.3f}")
    return [c[0] for c in cases]


def overlay(ax, base_img: np.ndarray, cam: np.ndarray | None, title: str):
    import matplotlib.pyplot as plt
    ax.imshow(base_img, cmap="gray", vmin=0, vmax=1)
    if cam is not None:
        ax.imshow(cam, cmap="jet", alpha=0.45, vmin=0, vmax=1)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def main():
    parser = argparse.ArgumentParser(description="Grad-CAM grid for ResShift-CXR")
    parser.add_argument("--data-dir", default=common.DATA_DIR)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    common.set_seed()
    common.ensure_dirs()
    torch.set_num_threads(args.threads)
    device = common.get_device()

    for path in (common.BASELINE_WEIGHTS, common.AUGMENTED_WEIGHTS):
        if not os.path.exists(path):
            raise SystemExit(f"Missing weights: {path}. Run `python train.py` first.")

    ds = common.PneumoniaDataset("test", resolution=common.IMG_SIZE, data_dir=args.data_dir)
    baseline = common.load_model(common.BASELINE_WEIGHTS, device)
    augmented = common.load_model(common.AUGMENTED_WEIGHTS, device)

    case_idxs = pick_cases(baseline, ds, device)

    cam_base = GradCAM(baseline, baseline.layer4)
    cam_aug = GradCAM(augmented, augmented.layer4)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ncols = 4
    fig, axes = plt.subplots(len(case_idxs), ncols,
                             figsize=(3.0 * ncols, 3.0 * len(case_idxs)), dpi=150)
    if len(case_idxs) == 1:
        axes = axes[None, :]
    col_titles = ["Input @128", "Baseline CAM @128",
                  f"Baseline CAM @{LOW_RES}", f"Augmented CAM @{LOW_RES}"]

    for row, idx in enumerate(case_idxs):
        label = "pneumonia" if int(ds.labels[idx]) == 1 else "normal"
        hi_gray = np.asarray(ds.raw_pil(idx).convert("L"), dtype=np.float32) / 255.0
        lo_gray = np.asarray(
            common.degrade_resolution(ds.raw_pil(idx), LOW_RES).convert("L"),
            dtype=np.float32) / 255.0

        x_hi = input_tensor(ds, idx, common.IMG_SIZE, device)
        x_lo = input_tensor(ds, idx, LOW_RES, device)

        cam_b_hi, p_b_hi = cam_base(x_hi)
        cam_b_lo, p_b_lo = cam_base(x_lo)
        cam_a_lo, p_a_lo = cam_aug(x_lo)

        overlay(axes[row, 0], hi_gray, None, f"Input @128\ntrue: {label}")
        overlay(axes[row, 1], hi_gray, upsample_cam(cam_b_hi), f"Baseline @128\nP(pneu)={p_b_hi:.2f}")
        overlay(axes[row, 2], lo_gray, upsample_cam(cam_b_lo), f"Baseline @{LOW_RES}\nP(pneu)={p_b_lo:.2f}")
        overlay(axes[row, 3], lo_gray, upsample_cam(cam_a_lo), f"Augmented @{LOW_RES}\nP(pneu)={p_a_lo:.2f}")

    for col, t in enumerate(col_titles):
        axes[0, col].set_title(axes[0, col].get_title(), fontsize=9)

    fig.suptitle("Grad-CAM: where each model looks as resolution drops", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    out = os.path.join(common.RESULTS_DIR, "gradcam_grid.png")
    fig.savefig(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
