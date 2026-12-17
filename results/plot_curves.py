"""Plot validation-loss curves from runs/*/seed*/metrics.csv."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

COND_LABELS = {
    "dup000": "0% duplicate",
    "dup025": "25% duplicate",
    "dup050": "50% duplicate",
}
COND_ORDER = ["dup000", "dup025", "dup050"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--out", default="results/loss_curves.png")
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    fig, ax = plt.subplots(figsize=(7.0, 4.2), dpi=160)

    for cond in COND_ORDER:
        seed_files = sorted(runs_dir.glob(f"{cond}/seed*/metrics.csv"))
        if not seed_files:
            continue
        frames = []
        for path in seed_files:
            df = pd.read_csv(path)
            df["tokens_seen"] = pd.to_numeric(df["tokens_seen"], errors="coerce")
            df["val_loss"] = pd.to_numeric(df["val_loss"], errors="coerce")
            df = df.dropna(subset=["tokens_seen", "val_loss"])
            if df.empty:
                continue
            df["run"] = path.parent.name
            frames.append(df[["tokens_seen", "val_loss", "run"]])
        if not frames:
            continue
        all_df = pd.concat(frames, ignore_index=True)
        all_df["tokens_b"] = all_df["tokens_seen"] / 1e9
        grouped = all_df.groupby("tokens_b")["val_loss"]
        mean = grouped.mean()
        lo = grouped.min()
        hi = grouped.max()
        ax.plot(mean.index, mean.values, label=COND_LABELS.get(cond, cond), linewidth=1.8)
        if len(seed_files) > 1:
            ax.fill_between(mean.index, lo.values, hi.values, alpha=0.15)

    ax.set_xlabel("Training tokens (B)")
    ax.set_ylabel("Validation loss (nats/token)")
    ax.set_title("Effect of document duplication at a fixed token budget")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))
    print(f"wrote {out} and {out.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
