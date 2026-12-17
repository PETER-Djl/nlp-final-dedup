"""Visual for the three duplicate-rate conditions (1B tokens each)."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="poster/figures/conditions_bars.png")
    args = parser.parse_args()

    labels = ["0% duplicate", "25% duplicate", "50% duplicate"]
    unique = np.array([1.0, 0.75, 0.5])
    dup = np.array([0.0, 0.25, 0.5])
    y = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(10.0, 4.4), dpi=220)
    ax.barh(y, unique, color="#8b5cf6", height=0.55, label="unique tokens")
    ax.barh(y, dup, left=unique, color="#f59e0b", height=0.55, label="duplicated tokens")

    for i in range(len(labels)):
        ax.text(unique[i] / 2, y[i], f"{unique[i]:.2f}B unique", ha="center", va="center", color="white", fontsize=15, fontweight="bold")
        if dup[i] > 0:
            ax.text(unique[i] + dup[i] / 2, y[i], f"{dup[i]:.2f}B dup", ha="center", va="center", color="#3b2b13", fontsize=14, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=15)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Fraction of the 1B-token budget", fontsize=14)
    ax.set_title("Same 1B-token budget, different duplicate rate", fontsize=17, pad=10)
    ax.tick_params(axis="x", labelsize=12)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.38), ncol=2, frameon=False, fontsize=13)
    ax.grid(True, axis="x", alpha=0.25)
    fig.tight_layout()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    print(f"wrote {out} and {out.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
