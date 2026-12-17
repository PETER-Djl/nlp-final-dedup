"""Bar chart of final validation loss per condition (with individual seeds)."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

COND_LABELS = {
    "dup000": "0% dup",
    "dup025": "25% dup",
    "dup050": "50% dup",
}
COND_ORDER = ["dup000", "dup025", "dup050"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--out", default="results/final_val_loss.png")
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    rows = []
    for cond in COND_ORDER:
        for path in sorted(runs_dir.glob(f"{cond}/seed*/metrics.csv")):
            df = pd.read_csv(path)
            df["val_loss"] = pd.to_numeric(df["val_loss"], errors="coerce")
            df["tokens_seen"] = pd.to_numeric(df["tokens_seen"], errors="coerce")
            df = df.dropna(subset=["val_loss"])
            if df.empty:
                continue
            rows.append(
                {
                    "condition": cond,
                    "seed": path.parent.name,
                    "val_loss": float(df.iloc[-1]["val_loss"]),
                    "tokens_seen": int(df.iloc[-1]["tokens_seen"]),
                }
            )

    if not rows:
        raise SystemExit("no metrics.csv found under runs/")

    data = pd.DataFrame(rows)
    summary = data.groupby("condition")["val_loss"].agg(["mean", "min", "max"]).reindex(COND_ORDER)

    fig, ax = plt.subplots(figsize=(5.2, 3.6), dpi=160)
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
        markersize=9,
        label="mean (min–max)",
    )
    for i, cond in enumerate(summary.index):
        sub = data[data["condition"] == cond]
        offsets = [-0.04, 0.04, 0.0][: len(sub)] if len(sub) > 1 else [0.0]
        ax.scatter(
            [i + o for o in offsets],
            sub["val_loss"],
            color="black",
            zorder=3,
            s=20,
            label="seed" if i == 0 else None,
        )
        ax.annotate(
            f"{summary.loc[cond, 'mean']:.4f}",
            (i, summary.loc[cond, "mean"]),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=8,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([COND_LABELS.get(c, c) for c in summary.index])
    ax.set_ylabel("Final validation loss")
    ax.set_title("Final loss vs. duplicate rate (zoomed)")
    ax.set_ylim(summary["min"].min() - 0.012, summary["max"].max() + 0.012)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))
    data.to_csv(out.with_suffix(".csv"), index=False)
    print(data.to_string(index=False))
    print(f"wrote {out}, {out.with_suffix('.pdf')}, {out.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
