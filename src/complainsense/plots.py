"""Figures used in the paper and the notebook."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9.5})


def _save(fig, path):
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=0.04)
    return fig


def training_curves(history, keys, title, path=None):
    fig, ax = plt.subplots(figsize=(7, 3))
    for key in keys:
        ax.plot(history.history[key], label=key)
    ax.set(title=title, xlabel="epoch")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return _save(fig, path)


def confusion_matrix(matrix, classes, title, path=None):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=40)
    ax.set_yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, matrix[i][j], ha="center", va="center", fontsize=8)
    ax.set(title=title, xlabel="Predicted", ylabel="True")
    fig.tight_layout()
    return _save(fig, path)


def results_summary(names, train_acc, test_acc, routing, path=None):
    """Train versus test accuracy beside the simulated routing time."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.4, 3.25), gridspec_kw={"width_ratios": [1.55, 1]})
    y = np.arange(len(names))[::-1]
    h = 0.4
    a.barh(y + h / 2, train_acc, h, color="#9DB7D9", label="Train")
    a.barh(y - h / 2, test_acc, h, color="#2563A8", label="Test")
    a.set_yticks(y, names)
    a.set_xlim(86, 101)
    a.set_xticks([88, 92, 96, 100])
    a.set_xlabel("Accuracy (%)")
    a.set_title("(a) Train vs test", fontweight="bold", fontsize=10)
    a.legend(loc="lower right", fontsize=8, frameon=False)
    a.spines[["top", "right"]].set_visible(False)
    a.grid(axis="x", alpha=0.25)

    manual = [routing["manual_h"], routing["manual_high_h"]]
    uwr = [routing["uwr_h"], routing["uwr_high_h"]]
    x, w = np.arange(2), 0.36
    b.bar(x - w / 2, manual, w, color="#B02A3F", label="Manual")
    b.bar(x + w / 2, uwr, w, color="#00737A", label="UWR")
    for xi, m, u in zip(x, manual, uwr):
        b.text(xi - w / 2, m + 1, f"{m:.0f}", ha="center", fontsize=8.5)
        b.text(xi + w / 2, u + 1, f"{u:.0f}", ha="center", fontsize=8.5, fontweight="bold")
    b.set_xticks(x, ["All", "High"])
    b.set_ylabel("Mean time (hours)")
    b.set_ylim(0, 70)
    b.set_title("(b) UWR routing", fontweight="bold", fontsize=10)
    b.legend(fontsize=8, frameon=False, loc="upper right")
    b.spines[["top", "right"]].set_visible(False)
    b.grid(axis="y", alpha=0.25)
    fig.tight_layout(w_pad=0.8)
    return _save(fig, path)
