"""Plot Δ validation loss vs the 0%-duplicate baseline."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

COND_ORDER = ["dup000", "dup025", "dup050"]
LABELS = {"dup025": "25% duplicate", "dup050": "50% duplicate"}


def load_series(runs_dir: Path, cond: str) -> pd.Series:
    frames = []
    for path in sorted(runs_dir.glob(f"{cond}/seed*/metrics.csv")):
        df = pd.read_csv(path)
        df["tokens_seen"] = pd.to_numeric(df["tokens_seen"], errors="coerce")
        df["val_loss"] = pd.to_numeric(df["val_loss"], errors="coerce")
        df = df.dropna(subset=["tokens_seen", "val_loss"])
        if not df.empty:
            frames.append(df[["tokens_seen", "val_loss"]])
    if not frames:
        raise FileNotFoundError(f"no metrics for {cond}")
    all_df = pd.concat(frames, ignore_index=True)
    return all_df.groupby("tokens_seen")["val_loss"].mean()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--out", default="results/loss_difference.png")
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    series = {cond: load_series(runs_dir, cond) for cond in COND_ORDER}
    base = series["dup000"]

    fig, ax = plt.subplots(figsize=(7.0, 4.0), dpi=160)
    for cond in ["dup025", "dup050"]:
        delta = (series[cond] - base).dropna()
        ax.plot(
            delta.index / 1e9,
            delta.values,
            label=LABELS[cond],
            linewidth=1.8,
        )
    ax.axhline(0.0, color="black", linewidth=1.0, linestyle="--")
    ax.set_xlabel("Training tokens (B)")
    ax.set_ylabel("Δ validation loss vs 0% duplicate")
    ax.set_title("Difference from the deduplicated baseline")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))
    print(f"wrote {out} and {out.with_suffix('.pdf')}")

    for cond in ["dup025", "dup050"]:
        delta = (series[cond] - base).dropna()
        print(
            f"{cond}: final Δ = {delta.iloc[-1]:+.5f}, "
            f"mean Δ = {delta.mean():+.5f}, max |Δ| = {delta.abs().max():.5f}"
        )


if __name__ == "__main__":
    main()
