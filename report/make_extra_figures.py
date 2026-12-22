"""Generate the uncertainty / generalization-gap figure for the report."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BUNDLE = ROOT / "results_bundle"

CONDS = ["dup000", "dup025", "dup050"]
LABELS = ["0%\nduplicate", "25%\nduplicate", "50%\nduplicate"]
COLORS = {"dup000": "#4C78A8", "dup025": "#F58518", "dup050": "#54A24B"}

summary = pd.read_csv(BUNDLE / "results" / "summary.csv")
summary[["condition", "seed"]] = summary["run"].str.split("/", expand=True)
summary["seed"] = summary["seed"].str.replace("seed", "", regex=False)

val = summary[summary["data"] == "val.bin"].copy()
pivot = val.pivot(index="seed", columns="condition", values="loss")[CONDS]

# last-20-step training loss from metrics
train_rows = []
for path in sorted((BUNDLE / "runs").glob("dup*/seed*/metrics.csv")):
    cond, seed = path.parent.parent.name, path.parent.name.replace("seed", "")
    df = pd.read_csv(path)
    df["train_loss"] = pd.to_numeric(df["train_loss"], errors="coerce")
    train_rows.append(
        {
            "condition": cond,
            "seed": seed,
            "train_last20": float(df["train_loss"].dropna().tail(20).mean()),
        }
    )
train_df = pd.DataFrame(train_rows)
mean_train = train_df.groupby("condition")["train_last20"].mean().reindex(CONDS)
mean_val = pivot.mean(axis=0).reindex(CONDS)
gap_mean = mean_val - mean_train

seed_gaps = {}
for seed in pivot.index:
    seed_gaps[seed] = (
        pivot.loc[seed].reindex(CONDS)
        - train_df[train_df["seed"] == seed].set_index("condition")["train_last20"].reindex(CONDS)
    ).to_numpy()

fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2), dpi=220)

# --- (a) paired seeds ---
ax = axes[0]
x = np.arange(3)
for i, seed in enumerate(pivot.index):
    ax.plot(
        x,
        pivot.loc[seed].to_numpy(),
        marker="o",
        markersize=5,
        linewidth=1.4,
        color=["#1f77b4", "#ff7f0e"][i],
        label=f"seed {seed}",
    )
ax.plot(x, mean_val.to_numpy(), color="black", linestyle="--", marker="s", markersize=5, linewidth=1.2, label="mean")
ax.set_xticks(x)
ax.set_xticklabels(LABELS)
ax.set_ylabel("Final validation loss (nats/token)")
ax.set_title("(a) Paired seeds flip the ranking", loc="left", fontsize=10)
ax.set_ylim(3.977, 4.028)
ax.grid(True, axis="y", alpha=0.25)
ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="upper left")

# --- (b) generalization gap ---
ax = axes[1]
ax.bar(x, gap_mean.to_numpy(), width=0.55, color="#d8b4fe", edgecolor="#7e22ce", linewidth=0.8, label="mean gap")
for i in range(3):
    ax.scatter(
        [x[i] - 0.12, x[i] + 0.12],
        [seed_gaps["1337"][i], seed_gaps["42"][i]],
        color="black",
        s=16,
        zorder=3,
        label="seed" if i == 0 else None,
    )
    ax.annotate(f"{gap_mean.to_numpy()[i]:+.3f}", (x[i], gap_mean.to_numpy()[i]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
ax.axhline(0.0, color="black", linewidth=0.8)
ax.set_xticks(x)
ax.set_xticklabels(LABELS)
ax.set_ylabel("Clean val loss − last-step train loss")
ax.set_title("(b) Generalization gap grows with duplication", loc="left", fontsize=10)
ax.grid(True, axis="y", alpha=0.25)
ax.legend(frameon=False, fontsize=7.5, loc="upper left")

fig.tight_layout()
for out in [HERE / "fig_seed_gap.png", HERE / "overleaf" / "fig_seed_gap.png"]:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    try:
        fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    except Exception as exc:  # Windows Smart App Control may block fontTools DLL
        print(f"pdf save skipped for {out}: {exc}")

# machine-readable table for the report
rows = []
for c in CONDS:
    rows.append(
        {
            "condition": c,
            "mean": float(mean_val[c]),
            "sd": float(pivot[c].std(ddof=1)),
            "seed1337": float(pivot.loc["1337", c]),
            "seed42": float(pivot.loc["42", c]),
            "mean_train_last20": float(mean_train[c]),
            "gap_val_minus_train": float(gap_mean[c]),
            "gap_1337": float(seed_gaps["1337"][CONDS.index(c)]),
            "gap_42": float(seed_gaps["42"][CONDS.index(c)]),
        }
    )
(HERE / "extra_figure_data.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
print(json.dumps(rows, indent=2))
