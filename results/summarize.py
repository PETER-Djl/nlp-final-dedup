"""Collect results/eval_*.json into a single CSV and print a loss table."""
from __future__ import annotations

import glob
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    rows = []
    for path in sorted(glob.glob("results/eval_*.json")):
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        ckpt = Path(payload["checkpoint"])
        run = f"{ckpt.parent.parent.name}/{ckpt.parent.name}"
        for r in payload["results"]:
            rows.append(
                {
                    "run": run,
                    "data": Path(r["file"]).name,
                    "loss": r["loss"],
                    "perplexity": r["perplexity"],
                    "bits_per_token": r["bits_per_token"],
                    "bits_per_byte": r.get("bits_per_byte"),
                }
            )

    if not rows:
        raise SystemExit("no results/eval_*.json found")

    df = pd.DataFrame(rows)
    out = Path("results/summary.csv")
    df.to_csv(out, index=False)
    print(df.pivot_table(index="run", columns="data", values="loss").to_string())
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
