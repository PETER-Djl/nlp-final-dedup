"""Two-panel poster figure: validation curves and Δ vs the 0% baseline."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

COND_ORDER = ["dup000", "dup025", "dup050"]
LABELS = {
    "dup000": "0% duplicate",
    "dup025": "25% duplicate",
    "dup050": "50% duplicate",
}
COLORS = {"dup000": "tab:blue", "dup025": "tab:orange", "dup050": "tab:green"}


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
    parser.add_argument("--out", default="results/main_figure.png")
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    series = {cond: load_series(runs_dir, cond) for cond in COND_ORDER}
    base = series["dup000"]

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 5.4), dpi=200)
    ax = axes[0]
    for cond in COND_ORDER:
        s = series[cond]
        ax.plot(s.index / 1e9, s.values, label=LABELS[cond], color=COLORS[cond], linewidth=1.8)
    ax.set_xlabel("Training tokens (B)")
    ax.set_ylabel("Validation loss (nats/token)")
    ax.set_title("(a) Validation loss", loc="left", fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1]
    for cond in ["dup025", "dup050"]:
        delta = (series[cond] - base).dropna()
        ax.plot(
            delta.index / 1e9,
            delta.values,
            label=LABELS[cond],
            color=COLORS[cond],
            linewidth=1.8,
        )
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_xlabel("Training tokens (B)")
    ax.set_ylabel("Δ loss vs 0% duplicate")
    ax.set_title("(b) Difference from baseline", loc="left", fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    print(f"wrote {out} and {out.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
