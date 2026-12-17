"""
Create the 0% / 25% / 50% document-duplication training sets.

The unique documents are nested: dup050 uses the first 500M unique tokens,
dup025 the first 750M, dup000 the first 1B. Duplicates are sampled with
replacement from the same unique set, so the only thing that changes across
conditions is how much of the fixed token budget is spent on repeated data.

Run:
  python data/make_conditions.py --config configs/base.yaml
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parents[1]))
from utils import ensure_dir, human_int, load_config, read_json, write_json  # noqa: E402


def load_index(path: Path) -> list[dict]:
    docs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                docs.append(json.loads(line))
    return docs


def select_docs(
    docs: list[dict], target_tokens: int
) -> list[tuple[int, int]]:
    """Take documents in order until exactly target_tokens tokens are selected."""
    selected: list[tuple[int, int]] = []
    remaining = target_tokens
    for doc in docs:
        if remaining <= 0:
            break
        length = int(doc["length"])
        take = min(length, remaining)
        selected.append((int(doc["offset"]), take))
        remaining -= take
    if remaining != 0:
        raise RuntimeError(
            f"not enough tokens: still need {remaining:,}; lower the target or build more data"
        )
    return selected


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_condition(
    out_path: Path,
    selected: list[tuple[int, int]],
    memmap: np.memmap,
    duplicate_tokens: int,
    rng: np.random.Generator,
) -> tuple[int, int]:
    """Write unique docs, then append duplicated docs until the budget is met."""
    unique_tokens = sum(length for _, length in selected)
    written_dup = 0
    num_dup_samples = 0

    with open(out_path, "wb", buffering=8 * 1024 * 1024) as f:
        for offset, length in tqdm(selected, desc=f"  unique -> {out_path.name}", unit="doc"):
            f.write(memmap[offset : offset + length].tobytes())

        pbar = tqdm(total=duplicate_tokens, desc=f"  duplicates -> {out_path.name}", unit="tok")
        while written_dup < duplicate_tokens:
            idx = int(rng.integers(0, len(selected)))
            offset, length = selected[idx]
            take = min(length, duplicate_tokens - written_dup)
            f.write(memmap[offset : offset + take].tobytes())
            written_dup += take
            num_dup_samples += 1
            pbar.update(take)
        pbar.close()

    expected_bytes = (unique_tokens + duplicate_tokens) * 2
    actual_bytes = out_path.stat().st_size
    if actual_bytes != expected_bytes:
        raise RuntimeError(
            f"{out_path}: size {actual_bytes:,} != expected {expected_bytes:,}"
        )
    return num_dup_samples, unique_tokens


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--no-sha", action="store_true", help="skip hashing 2GB files")
    args = parser.parse_args()

    cfg = load_config(args.config)
    dcfg = cfg["data"]
    out_dir = ensure_dir(dcfg["output_dir"])
    meta = read_json(out_dir / "meta.json")
    docs = load_index(out_dir / meta["index_file"])
    tokens_path = out_dir / meta["tokens_file"]

    print(f"[conditions] {len(docs):,} documents, {human_int(meta['total_tokens'])} tokens")
    memmap = np.memmap(tokens_path, dtype=np.uint16, mode="r")

    train_docs = [d for d in docs if d["split"] == "train"]
    val_docs = [d for d in docs if d["split"] == "val"]
    rng = np.random.default_rng(int(dcfg.get("seed", 42)))
    rng_val = np.random.default_rng(int(dcfg.get("seed", 42)) + 1)
    train_docs = [train_docs[i] for i in rng.permutation(len(train_docs))]
    val_docs = [val_docs[i] for i in rng_val.permutation(len(val_docs))]

    conditions = {}
    for name, spec in dcfg["conditions"].items():
        unique_target = int(spec["unique_tokens"])
        total_target = int(spec["total_tokens"])
        if unique_target > total_target:
            raise ValueError(f"{name}: unique_tokens > total_tokens")
        print(f"\n[conditions] {name}: unique={human_int(unique_target)}, total={human_int(total_target)}")

        selected = select_docs(train_docs, unique_target)
        duplicate_target = total_target - unique_target
        out_path = out_dir / f"train_{name}.bin"

        num_dup_samples, unique_tokens = write_condition(
            out_path, selected, memmap, duplicate_target, rng
        )
        size_hash = None if args.no_sha else sha256_file(out_path)
        conditions[name] = {
            "file": str(out_path),
            "unique_tokens": unique_tokens,
            "duplicate_tokens": duplicate_target,
            "total_tokens": unique_tokens + duplicate_target,
            "duplicate_rate": duplicate_target / max(1, unique_tokens + duplicate_target),
            "num_unique_docs": len(selected),
            "num_duplicate_samples": num_dup_samples,
            "sha256": size_hash,
        }
        print(
            f"  wrote {out_path} "
            f"({out_path.stat().st_size / 1e9:.2f} GB, "
            f"dup_rate={conditions[name]['duplicate_rate']:.1%})"
        )

    # Clean validation set, shared by all conditions.
    val_target = int(dcfg["val_tokens"])
    val_selected = select_docs(val_docs, val_target)
    val_path = out_dir / "val.bin"
    with open(val_path, "wb", buffering=8 * 1024 * 1024) as f:
        for offset, length in tqdm(val_selected, desc="  val.bin", unit="doc"):
            f.write(memmap[offset : offset + length].tobytes())
    assert val_path.stat().st_size == val_target * 2

    # Optional: a 50%-duplicated validation set, to see whether the ranking
    # changes when the evaluation distribution itself contains duplicates.
    val_dup_path = None
    if val_target >= 2:
        val_dup_unique = val_target // 2
        val_dup_selected = select_docs(val_docs, val_dup_unique)
        val_dup_path = out_dir / "val_dup050.bin"
        write_condition(
            val_dup_path,
            val_dup_selected,
            memmap,
            val_target - val_dup_unique,
            np.random.default_rng(int(dcfg.get("seed", 42)) + 2),
        )

    result = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": int(dcfg.get("seed", 42)),
        "train_tokens_target": int(next(iter(dcfg["conditions"].values()))["total_tokens"]),
        "val_tokens": val_target,
        "conditions": conditions,
        "val": {
            "file": str(val_path),
            "tokens": val_target,
            "sha256": None if args.no_sha else sha256_file(val_path),
        },
        "val_dup050": (
            None
            if val_dup_path is None
            else {
                "file": str(val_dup_path),
                "tokens": val_target,
                "sha256": None if args.no_sha else sha256_file(val_dup_path),
            }
        ),
    }
    write_json(out_dir / "conditions.json", result)

    # Append condition table to the data card.
    card_path = out_dir / "data_card.md"
    lines = [
        "",
        "## 实验条件",
        "",
        "| 条件 | 唯一 token | 重复 token | 总 token | 重复率 | 唯一文档数 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, c in conditions.items():
        lines.append(
            f"| `{name}` | {c['unique_tokens']:,} | {c['duplicate_tokens']:,} | "
            f"{c['total_tokens']:,} | {c['duplicate_rate']:.1%} | {c['num_unique_docs']:,} |"
        )
    lines += [
        "",
        "去重/重复方法：从精确去重的 OpenWebText 基座中按 token 预算取嵌套的唯一文档前缀，"
        "再从同一前缀中有放回地采样文档并拼接，直到达到固定总 token 数。",
        "",
    ]
    with open(card_path, "a", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("\n[conditions] done")
    print(json.dumps(result, indent=2, ensure_ascii=False)[:4000])


if __name__ == "__main__":
    main()
