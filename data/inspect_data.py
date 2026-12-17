"""Print corpus/condition statistics and decode a few samples."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import tiktoken

sys.path.append(str(Path(__file__).resolve().parents[1]))
from utils import human_int, load_config, read_json  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--samples", type=int, default=2)
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_dir = Path(args.data_dir or cfg["data"]["output_dir"])
    meta = read_json(data_dir / "meta.json")
    conditions_path = data_dir / "conditions.json"

    print("=== corpus ===")
    for key in (
        "dataset",
        "tokenizer",
        "total_tokens",
        "train_tokens",
        "val_tokens",
        "num_streamed_docs",
        "num_kept_docs",
        "num_docs",
        "num_train_docs",
        "num_val_docs",
        "exact_duplicates_removed",
        "natural_duplicate_rate",
        "kept_rate",
        "bytes_per_token",
        "val_bytes_per_token",
    ):
        print(f"{key:>26}: {meta.get(key, 'n/a')}")

    tokens_path = data_dir / meta["tokens_file"]
    print(f"{'tokens_file':>26}: {tokens_path} ({tokens_path.stat().st_size / 1e9:.2f} GB)")
    expected = meta["total_tokens"] * 2
    print(f"{'size check':>26}: {tokens_path.stat().st_size == expected}")

    if conditions_path.exists():
        cond = read_json(conditions_path)
        print("\n=== conditions ===")
        for name, c in cond["conditions"].items():
            path = Path(c["file"])
            ok = path.exists() and path.stat().st_size == c["total_tokens"] * 2
            print(
                f"{name:>8}: unique={human_int(c['unique_tokens'])}, "
                f"dup={human_int(c['duplicate_tokens'])}, "
                f"total={human_int(c['total_tokens'])}, "
                f"rate={c['duplicate_rate']:.1%}, size_ok={ok}"
            )
        val = cond["val"]
        print(f"{'val':>8}: tokens={human_int(val['tokens'])}, size_ok={Path(val['file']).stat().st_size == val['tokens'] * 2}")

    # Decode a few samples.
    enc = tiktoken.get_encoding(meta["tokenizer"])
    mm = np.memmap(tokens_path, dtype=np.uint16, mode="r")
    print("\n=== samples (first 400 chars) ===")
    # use the index to find document boundaries
    index_path = data_dir / meta["index_file"]
    shown = 0
    with open(index_path, "r", encoding="utf-8") as f:
        for line in f:
            if shown >= args.samples:
                break
            import json

            d = json.loads(line)
            ids = mm[d["offset"] : d["offset"] + min(d["length"], 400)].tolist()
            print(f"\n[{d['split']}] chars={d['chars']} tokens={d['length']}")
            print(enc.decode(ids)[:400].replace("\n", " "))
            shown += 1


if __name__ == "__main__":
    main()
