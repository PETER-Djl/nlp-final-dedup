"""Final validation-loss point plot using results/summary.csv (50-batch eval)."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

COND_ORDER = ["dup000", "dup025", "dup050"]
COND_LABELS = {
    "dup000": "0% duplicate",
    "dup025": "25% duplicate",
    "dup050": "50% duplicate",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", default="results/summary.csv")
    parser.add_argument("--out", default="results/final_val_loss_eval.png")
    args = parser.parse_args()

    df = pd.read_csv(args.summary)
    df = df[df["data"] == "val.bin"].copy()
    df["condition"] = df["run"].str.split("/").str[0]
    df["loss"] = pd.to_numeric(df["loss"], errors="coerce")
    df = df.dropna(subset=["loss"])

    summary = (
        df.groupby("condition")["loss"]
        .agg(["mean", "min", "max"])
        .reindex(COND_ORDER)
    )

    fig, ax = plt.subplots(figsize=(5.4, 4.6), dpi=180)
    x = list(range(len(summary)))
    means = summary["mean"].values
    lower = means - summary["min"].values
    upper = summary["max"].values - means

    ax.errorbar(
        x,
        means,
        yerr=[lower, upper],
        fmt="o",
        color="tab:blue",
        ecolor="tab:blue",
        capsize=6,
        markersize=10,
        label="mean (min–max)",
    )
    for i, cond in enumerate(summary.index):
        sub = df[df["condition"] == cond]
        offsets = [-0.04, 0.04, 0.0][: len(sub)] if len(sub) > 1 else [0.0]
        ax.scatter(
            [i + o for o in offsets],
            sub["loss"],
            color="black",
            zorder=3,
            s=22,
            label="seed" if i == 0 else None,
        )
        ax.annotate(
            f"{summary.loc[cond, 'mean']:.4f}",
            (i, summary.loc[cond, "mean"]),
            textcoords="offset points",
            xytext=(0, 11),
            ha="center",
            fontsize=9,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([COND_LABELS[c] for c in summary.index])
    ax.set_ylabel("Final validation loss (nats/token)")
    ax.set_title("Final loss vs. duplicate rate (50-batch eval)")
    ax.set_ylim(summary["min"].min() - 0.012, summary["max"].max() + 0.012)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))
    summary.to_csv(out.with_suffix(".csv"))
    print(summary.to_string())
    print(f"wrote {out}, {out.with_suffix('.pdf')}, {out.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
