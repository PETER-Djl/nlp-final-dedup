import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = ROOT / "results_bundle"

summary = pd.read_csv(BUNDLE / "results" / "summary.csv")
summary[["condition", "seed"]] = summary["run"].str.split("/", expand=True)
summary["seed"] = summary["seed"].str.replace("seed", "", regex=False)

out = {}

# --- final validation stats ---
val = summary[summary["data"] == "val.bin"].copy()
stats = {}
for cond, g in val.groupby("condition"):
    x = g["loss"].to_numpy(float)
    stats[cond] = {
        "values": x.tolist(),
        "mean": float(x.mean()),
        "sd": float(x.std(ddof=1)),
        "min": float(x.min()),
        "max": float(x.max()),
        "range": float(x.max() - x.min()),
    }
out["final_val"] = stats

# paired seed differences (condition - dup000, same seed)
pivot = val.pivot(index="seed", columns="condition", values="loss")
out["paired"] = {
    "rows": pivot.to_dict(orient="index"),
    "delta": {
        c: {s: float(pivot.loc[s, c] - pivot.loc[s, "dup000"]) for s in pivot.index}
        for c in ["dup025", "dup050"]
    },
}

# Welch t / rough 95% CI for dup050 - dup000, and dup025 - dup000
try:
    from scipy import stats as st

    welch = {}
    for c in ["dup025", "dup050"]:
        a = val[val.condition == c]["loss"].to_numpy(float)
        b = val[val.condition == "dup000"]["loss"].to_numpy(float)
        t, p = st.ttest_ind(a, b, equal_var=False)
        diff = a.mean() - b.mean()
        se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
        df = (a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)) ** 2 / (
            (a.var(ddof=1) / len(a)) ** 2 / (len(a) - 1)
            + (b.var(ddof=1) / len(b)) ** 2 / (len(b) - 1)
        )
        crit = st.t.ppf(0.975, df)
        welch[c] = {
            "diff": float(diff),
            "se": float(se),
            "df": float(df),
            "t": float(t),
            "p": float(p),
            "ci95": [float(diff - crit * se), float(diff + crit * se)],
        }
    out["welch"] = welch

    # rough power: n per group needed for 80% power, alpha=.05 two-sided, using pooled SD
    power = {}
    for c in ["dup025", "dup050"]:
        a = val[val.condition == c]["loss"].to_numpy(float)
        b = val[val.condition == "dup000"]["loss"].to_numpy(float)
        sd = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
        delta = abs(a.mean() - b.mean())
        z = st.norm.ppf(0.975) + st.norm.ppf(0.80)
        n = 2 * (z * sd / delta) ** 2 if delta > 0 else float("inf")
        power[c] = {"pooled_sd": float(sd), "delta": float(delta), "n_per_group_80pct": float(n)}
    out["power"] = power
except Exception as e:  # pragma: no cover
    out["scipy_error"] = repr(e)

# --- evaluation-set means / deltas ---
ev = summary.groupby(["condition", "data"])["loss"].mean().unstack()
out["eval_set_means"] = ev.to_dict(orient="index")
if "val.bin" in ev.columns:
    out["eval_set_delta_vs_val"] = (ev.sub(ev["val.bin"], axis=0)).to_dict(orient="index")

# --- training curves: mean over seeds at selected token milestones ---
rows = []
for path in sorted((BUNDLE / "runs").glob("dup*/seed*/metrics.csv")):
    cond, seed = path.parent.parent.name, path.parent.name
    df = pd.read_csv(path)
    df["val_loss"] = pd.to_numeric(df["val_loss"], errors="coerce")
    df = df.dropna(subset=["val_loss"])
    for target in [0.1e9, 0.2e9, 0.4e9, 0.6e9, 0.8e9, 1.0e9]:
        sub = df[df["tokens_seen"] >= target]
        if len(sub):
            r = sub.iloc[0]
            rows.append({"condition": cond, "seed": seed, "target": target / 1e9, "tokens": int(r["tokens_seen"]), "val_loss": float(r["val_loss"])})
curve = pd.DataFrame(rows)
milestones = curve.groupby(["condition", "target"])["val_loss"].agg(["mean"]).reset_index()
out["milestones"] = milestones.to_dict(orient="records")
piv_m = milestones.pivot(index="target", columns="condition", values="mean")
if "dup000" in piv_m.columns:
    out["milestone_delta"] = {
        "dup025": (piv_m["dup025"] - piv_m["dup000"]).round(5).to_dict(),
        "dup050": (piv_m["dup050"] - piv_m["dup000"]).round(5).to_dict(),
    }

# --- curve-level deltas vs baseline (per seed pair) ---
frames = []
for path in sorted((BUNDLE / "runs").glob("dup*/seed*/metrics.csv")):
    cond, seed = path.parent.parent.name, path.parent.name
    df = pd.read_csv(path)
    df["val_loss"] = pd.to_numeric(df["val_loss"], errors="coerce")
    df = df.dropna(subset=["val_loss"])[["tokens_seen", "val_loss"]].copy()
    df["condition"] = cond
    df["seed"] = seed
    frames.append(df)
all_curves = pd.concat(frames, ignore_index=True)
mi = all_curves.pivot_table(index=["seed", "tokens_seen"], columns="condition", values="val_loss").reset_index()
for c in ["dup025", "dup050"]:
    mi[f"delta_{c}"] = mi[c] - mi["dup000"]
out["curve_delta_summary"] = {
    c: {
        "mean": float(mi[f"delta_{c}"].mean()),
        "median": float(mi[f"delta_{c}"].median()),
        "max_abs": float(mi[f"delta_{c}"].abs().max()),
        "positive_frac": float((mi[f"delta_{c}"] > 0).mean()),
    }
    for c in ["dup025", "dup050"]
}

# --- conditions / duplication stats ---
cond = json.loads((BUNDLE / "data" / "processed" / "conditions.json").read_text(encoding="utf-8"))
out["conditions"] = cond["conditions"]
out["val_tokens"] = cond.get("val_tokens")

print(json.dumps(out, indent=2, ensure_ascii=False))
