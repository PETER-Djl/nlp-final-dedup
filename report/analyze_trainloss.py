import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = ROOT / "results_bundle"

rows = []
for path in sorted((BUNDLE / "runs").glob("dup*/seed*/metrics.csv")):
    cond, seed = path.parent.parent.name, path.parent.name
    df = pd.read_csv(path)
    for c in ["train_loss", "val_loss"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    tr = df["train_loss"].dropna()
    va = df["val_loss"].dropna()
    rows.append(
        {
            "condition": cond,
            "seed": seed,
            "last_train_loss_20": float(tr.tail(20).mean()),
            "last_train_loss_5": float(tr.tail(5).mean()),
            "last_val_loss": float(va.iloc[-1]),
            "final_train_minus_val": float(tr.tail(20).mean() - va.iloc[-1]),
        }
    )

out = pd.DataFrame(rows)
print(out.to_string(index=False))
print("\ncondition means:")
print(out.groupby("condition").mean(numeric_only=True).to_string())
print("\ncondition sd:")
print(out.groupby("condition").std(numeric_only=True).to_string())
