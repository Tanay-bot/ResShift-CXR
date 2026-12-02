"""
ResShift-CXR -- step 2: evaluate both models across resolutions.

Loads the baseline and resolution-augmented models and evaluates each on the
*official test split*, degraded to each resolution in common.RESOLUTIONS. For
every (model, resolution) pair it records AUC (headline metric, because the
classes are imbalanced), accuracy, and balanced accuracy.

Outputs:
    results/results.csv            -- tidy long-format results
    results/results_table.md       -- markdown tables for the README
    results/auc_vs_resolution.png  -- AUC vs resolution, one line per model

Usage:
    python evaluate.py
"""

from __future__ import annotations

import argparse
import csv
import os

import torch
from torch.utils.data import DataLoader

import common


def evaluate_model(mode: str, weights_path: str, batch_size: int, data_dir: str,
                   device: torch.device) -> list[dict]:
    model = common.load_model(weights_path, device)
    rows = []
    for res in common.RESOLUTIONS:
        ds = common.PneumoniaDataset("test", resolution=res, data_dir=data_dir)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2)
        probs, labels = common.predict_scores(model, loader, device)
        m = common.compute_metrics(probs, labels)
        rows.append({"model": mode, "resolution": res, **m})
        print(f"[{mode:9s}] res={res:3d}  AUC={m['auc']:.4f}  "
              f"acc={m['accuracy']:.4f}  bal_acc={m['balanced_accuracy']:.4f}")
    return rows


def write_csv(rows: list[dict], path: str) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["model", "resolution", "auc", "accuracy", "balanced_accuracy"]
        )
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    print(f"wrote {path}")


def _pivot(rows, metric):
    models = ["baseline", "augmented"]
    header = "| Model | " + " | ".join(f"{r}px" for r in common.RESOLUTIONS) + " |"
    sep = "|" + "---|" * (len(common.RESOLUTIONS) + 1)
    lines = [header, sep]
    for mode in models:
        cells = []
        for res in common.RESOLUTIONS:
            v = next(r[metric] for r in rows if r["model"] == mode and r["resolution"] == res)
            cells.append(f"{v:.3f}")
        lines.append(f"| {common.MODEL_NAMES[mode]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_tables(rows: list[dict], path: str) -> str:
    auc_tbl = _pivot(rows, "auc")
    acc_tbl = _pivot(rows, "accuracy")
    text = (
        "### Test AUC by resolution\n\n" + auc_tbl +
        "\n\n### Test accuracy by resolution\n\n" + acc_tbl + "\n"
    )
    with open(path, "w") as f:
        f.write(text)
    print(f"wrote {path}")
    print("\n" + text)
    return text


def plot_auc(rows: list[dict], path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = list(range(len(common.RESOLUTIONS)))
    xticks = [f"{r}px" for r in common.RESOLUTIONS]
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    styles = {"baseline": dict(color="#C44E52", marker="o"),
              "augmented": dict(color="#4C72B0", marker="s")}
    for mode in ["baseline", "augmented"]:
        ys = [next(r["auc"] for r in rows if r["model"] == mode and r["resolution"] == res)
              for res in common.RESOLUTIONS]
        ax.plot(x, ys, label=common.MODEL_NAMES[mode], linewidth=2.2, markersize=7,
                **styles[mode])
        for xi, yi in zip(x, ys):
            ax.annotate(f"{yi:.3f}", (xi, yi), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(xticks)
    ax.set_xlabel("Test image resolution (high → low)")
    ax.set_ylabel("AUC")
    ax.set_title("Pneumonia classifier AUC vs. image resolution")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(path)
    print(f"wrote {path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate ResShift-CXR models")
    parser.add_argument("--batch-size", type=int, default=128)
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

    rows = []
    rows += evaluate_model("baseline", common.BASELINE_WEIGHTS, args.batch_size,
                           args.data_dir, device)
    rows += evaluate_model("augmented", common.AUGMENTED_WEIGHTS, args.batch_size,
                           args.data_dir, device)

    write_csv(rows, os.path.join(common.RESULTS_DIR, "results.csv"))
    write_tables(rows, os.path.join(common.RESULTS_DIR, "results_table.md"))
    plot_auc(rows, os.path.join(common.RESULTS_DIR, "auc_vs_resolution.png"))


if __name__ == "__main__":
    main()
