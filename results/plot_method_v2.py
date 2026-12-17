"""Larger, vertical method flow diagram (poster v2)."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def box(ax, x, y, w, h, text, fc, fontsize=16):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.03,rounding_size=0.12",
            facecolor=fc,
            edgecolor="black",
            linewidth=1.2,
        )
    )
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="->",
            mutation_scale=18,
            linewidth=1.6,
            color="black",
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="poster/figures/method_diagram_v2.png")
    args = parser.parse_args()

    fig, ax = plt.subplots(figsize=(10.0, 7.4), dpi=220)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.4)
    ax.axis("off")

    box(ax, 1.0, 6.2, 8.0, 0.9, "OpenWebText\n1.1M documents · 1.2B tokens", "#dbeafe", 16)
    arrow(ax, 5.0, 6.2, 5.0, 5.6)

    box(ax, 1.0, 4.7, 8.0, 0.9, "Exact document dedup\n0 exact duplicates in this subset", "#fef3c7", 16)
    arrow(ax, 5.0, 4.7, 5.0, 4.1)

    box(
        ax,
        0.7,
        2.1,
        8.6,
        2.0,
        "Three conditions · 1B tokens each\n"
        "0%: 1.0B unique      25%: 0.75B unique + 0.25B dup\n"
        "50%: 0.5B unique + 0.5B dup",
        "#ede9fe",
        13.5,
    )
    arrow(ax, 5.0, 2.1, 5.0, 1.55)

    box(ax, 1.0, 0.55, 8.0, 1.0, "Train 60M GPT · 2 seeds\nEvaluate on 10M clean held-out tokens", "#fee2e2", 16)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    print(f"wrote {out} and {out.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
