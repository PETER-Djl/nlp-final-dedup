"""Wide horizontal method flow diagram for the portrait template poster."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def box(ax, x, y, w, h, text, fc, fontsize=9):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=fc,
            edgecolor="black",
            linewidth=1.0,
        )
    )
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="->",
            mutation_scale=12,
            linewidth=1.2,
            color="black",
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="poster/figures/method_diagram_wide.png")
    args = parser.parse_args()

    fig, ax = plt.subplots(figsize=(10.0, 4.2), dpi=240)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    box(ax, 0.2, 3.2, 2.2, 0.7, "OpenWebText\n1.1M docs", "#dbeafe")
    box(ax, 2.9, 3.2, 2.4, 0.7, "Exact dedup\n0% natural duplicates", "#fef3c7")
    box(ax, 5.8, 3.2, 2.2, 0.7, "Unique pool\n1.2B tokens", "#dcfce7")
    arrow(ax, 2.4, 3.55, 2.9, 3.55)
    arrow(ax, 5.3, 3.55, 5.8, 3.55)

    box(
        ax,
        1.4,
        1.85,
        7.2,
        0.85,
        "Three conditions · 1B tokens each\n"
        "0%: 1.0B unique    25%: 0.75B unique + 0.25B dup    50%: 0.5B unique + 0.5B dup",
        "#ede9fe",
        fontsize=8.5,
    )
    arrow(ax, 6.9, 3.2, 6.9, 2.7)

    box(ax, 0.9, 0.55, 3.4, 0.8, "Train 60M GPT\n1B tokens · 2 seeds", "#fee2e2")
    box(ax, 5.5, 0.55, 3.4, 0.8, "Evaluate on 10M\nclean held-out tokens", "#e5e7eb")
    arrow(ax, 3.6, 1.85, 3.6, 1.35)
    arrow(ax, 4.3, 0.95, 5.5, 0.95)

    ax.text(
        0.2,
        0.12,
        "Fixed: GPT-2 tokenizer · 8 layers / 8 heads / 576 dim · context 1024 · AdamW · lr 6e-4 · 2 seeds",
        fontsize=8,
        color="#374151",
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    print(f"wrote {out} and {out.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
