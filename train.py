"""
ResShift-CXR -- step 1: train the classifiers.

Trains two ResNet-18 pneumonia classifiers on PneumoniaMNIST (128x128):

  * baseline   -- always sees full-resolution images.
  * augmented  -- each training image is randomly downsampled to a lower
                  resolution (and scaled back up) before the model sees it.

Everything else -- the pretrained initialization, data order, horizontal-flip
augmentation, optimizer, and schedule -- is identical, so resolution
augmentation is the only variable that differs between the two models.

Both models are selected by best validation AUC and saved to weights/.

Usage:
    python train.py                 # trains both models
    python train.py --mode baseline
    python train.py --mode augmented
"""

from __future__ import annotations

import argparse
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import common


def make_loaders(mode: str, batch_size: int, data_dir: str):
    if mode == "baseline":
        train_ds = common.PneumoniaDataset(
            "train", resolution=common.IMG_SIZE, train_augment=True, data_dir=data_dir
        )
    elif mode == "augmented":
        train_ds = common.PneumoniaDataset(
            "train", random_resolution=common.AUG_RESOLUTIONS, train_augment=True,
            data_dir=data_dir,
        )
    else:
        raise ValueError(mode)

    # Validation is always at native resolution (model selection criterion).
    val_ds = common.PneumoniaDataset("val", resolution=common.IMG_SIZE, data_dir=data_dir)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2)
    return train_ds, train_loader, val_loader


def pos_weight_from(train_ds: common.PneumoniaDataset) -> torch.Tensor:
    """BCE pos_weight = n_negative / n_positive to counter class imbalance."""
    s = train_ds.stats()
    return torch.tensor([s.n_normal / s.n_pneumonia], dtype=torch.float32)


def train_one(mode: str, args, device: torch.device) -> dict:
    # Reseed before each model so both get the same init + data shuffling,
    # isolating resolution augmentation as the only difference.
    common.set_seed(args.seed)

    train_ds, train_loader, val_loader = make_loaders(mode, args.batch_size, args.data_dir)
    print(f"\n=== Training [{mode}] === train={train_ds.stats()}")

    model = common.build_model(pretrained=True).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_from(train_ds).to(device))

    out_path = common.BASELINE_WEIGHTS if mode == "baseline" else common.AUGMENTED_WEIGHTS
    best_auc, best_epoch, epochs_no_improve = -1.0, -1, 0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x).squeeze(1)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running += loss.item() * x.size(0)
        train_loss = running / len(train_loader.dataset)

        probs, labels = common.predict_scores(model, val_loader, device)
        m = common.compute_metrics(probs, labels)
        dt = time.time() - t0
        history.append({"epoch": epoch, "train_loss": train_loss, **m})
        flag = ""
        if m["auc"] > best_auc:
            best_auc, best_epoch, epochs_no_improve = m["auc"], epoch, 0
            torch.save(model.state_dict(), out_path)
            flag = "  <- best (saved)"
        else:
            epochs_no_improve += 1
        print(
            f"[{mode}] epoch {epoch:2d}/{args.epochs}  "
            f"loss={train_loss:.4f}  val_auc={m['auc']:.4f}  "
            f"val_acc={m['accuracy']:.4f}  bal_acc={m['balanced_accuracy']:.4f}  "
            f"({dt:.0f}s){flag}"
        )
        if epochs_no_improve >= args.patience:
            print(f"[{mode}] early stop: no val-AUC gain for {args.patience} epochs")
            break

    print(f"[{mode}] best val AUC {best_auc:.4f} at epoch {best_epoch} -> {out_path}")
    return {"mode": mode, "best_auc": best_auc, "best_epoch": best_epoch, "history": history}


def main():
    parser = argparse.ArgumentParser(description="Train ResShift-CXR classifiers")
    parser.add_argument("--mode", choices=["baseline", "augmented", "both"], default="both")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--seed", type=int, default=common.SEED)
    parser.add_argument("--data-dir", default=common.DATA_DIR)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    common.ensure_dirs()
    torch.set_num_threads(args.threads)
    device = common.get_device()
    print(f"device={device}  threads={args.threads}  seed={args.seed}")

    modes = ["baseline", "augmented"] if args.mode == "both" else [args.mode]
    for mode in modes:
        train_one(mode, args, device)


if __name__ == "__main__":
    main()
