"""
Build a tokenized, exact-deduplicated OpenWebText corpus.

Output (in data.output_dir):
  tokens.bin    uint16 GPT-2 tokens, all documents concatenated
  index.jsonl   one JSON object per document: offset, length, split, hash
  meta.json     dataset/tokenizer/counts/bytes-per-token
  data_card.md  human-readable data card

Run:
  python data/build_corpus.py --config configs/base.yaml
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Must be set before importing datasets.
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np
import tiktoken
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parents[1]))
from utils import ensure_dir, human_int, load_config, write_json  # noqa: E402


def normalize(text: str) -> str:
    return " ".join(text.split())


def doc_hash(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()


def iter_local_texts(path: str, seed: int) -> list[dict]:
    """Read a local .txt file/directory as documents (for offline smoke tests)."""
    import random

    p = Path(path)
    files = [p] if p.is_file() else sorted(p.rglob("*.txt"))
    docs: list[dict] = []
    for fp in files:
        text = fp.read_text(encoding="utf-8", errors="ignore")
        for para in text.split("\n\n"):
            para = para.strip()
            if para:
                docs.append({"text": para})
    random.Random(seed).shuffle(docs)
    return docs


def build(config_path: str, input_text: str | None = None) -> None:
    cfg = load_config(config_path)
    dcfg = cfg["data"]
    out_dir = ensure_dir(dcfg["output_dir"])
    tokens_path = out_dir / "tokens.bin"
    index_path = out_dir / "index.jsonl"
    meta_path = out_dir / "meta.json"

    tokenizer_name = dcfg.get("tokenizer", "gpt2")
    enc = tiktoken.get_encoding(tokenizer_name)

    pool_tokens = int(dcfg["pool_tokens"])
    val_target = int(dcfg["val_tokens"])
    min_chars = int(dcfg.get("min_chars", 100))
    max_chars = int(dcfg.get("max_chars", 200_000))
    max_docs = dcfg.get("max_docs")
    seed = int(dcfg.get("seed", 42))
    shuffle_buffer = int(dcfg.get("shuffle_buffer", 10_000))

    input_text = input_text or dcfg.get("input_text")
    if input_text:
        print(f"[data] loading local text {input_text}")
        ds = iter_local_texts(input_text, seed)
    else:
        from datasets import load_dataset

        print(f"[data] loading {dcfg['dataset']} split={dcfg.get('split', 'train')} (streaming)")
        ds = load_dataset(
            dcfg["dataset"],
            split=dcfg.get("split", "train"),
            streaming=True,
        )
        ds = ds.shuffle(seed=seed, buffer_size=shuffle_buffer)

    seen: set[bytes] = set()
    total_tokens = 0
    train_tokens = 0
    val_tokens = 0
    total_chars = 0
    train_chars = 0
    val_chars = 0
    num_docs = 0
    num_train_docs = 0
    num_val_docs = 0
    duplicates = 0
    skipped_short = 0
    skipped_long = 0

    t0 = time.time()
    pbar = tqdm(desc="docs", unit="doc")
    with open(tokens_path, "wb", buffering=1024 * 1024) as f_tokens, open(
        index_path, "w", encoding="utf-8", buffering=1024 * 1024
    ) as f_index:
        for doc in ds:
            num_docs += 1
            pbar.update(1)

            text = doc.get("text") or doc.get("content") or ""
            text = normalize(text)
            if len(text) < min_chars:
                skipped_short += 1
                continue
            if len(text) > max_chars:
                skipped_long += 1
                continue

            h = doc_hash(text)
            if h in seen:
                duplicates += 1
                continue
            seen.add(h)

            ids = enc.encode_ordinary(text)
            if not ids:
                continue

            n_chars = len(text.encode("utf-8"))
            split = "val" if val_tokens < val_target else "train"
            if split == "val":
                remaining = val_target - val_tokens
                if remaining <= 0:
                    split = "train"
                elif len(ids) > remaining:
                    ids = ids[:remaining]

            if split == "train" and train_tokens >= pool_tokens:
                # We already have enough training tokens; stop after val is full.
                if val_tokens >= val_target:
                    break
                continue

            arr = np.asarray(ids, dtype=np.uint16)
            offset = total_tokens
            arr.tofile(f_tokens)

            record = {
                "offset": offset,
                "length": int(arr.size),
                "split": split,
                "hash": h.hex(),
                "chars": n_chars,
            }
            f_index.write(json.dumps(record, ensure_ascii=False) + "\n")

            total_tokens += int(arr.size)
            total_chars += n_chars
            if split == "val":
                val_tokens += int(arr.size)
                val_chars += n_chars
                num_val_docs += 1
            else:
                train_tokens += int(arr.size)
                train_chars += n_chars
                num_train_docs += 1

            if num_docs % 1000 == 0:
                pbar.set_postfix(
                    train=human_int(train_tokens),
                    val=human_int(val_tokens),
                    dup=duplicates,
                    docs=num_docs,
                )
            if max_docs is not None and num_docs >= int(max_docs):
                break
            if train_tokens >= pool_tokens and val_tokens >= val_target:
                break

    pbar.close()
    elapsed = time.time() - t0

    if val_tokens < val_target:
        raise RuntimeError(
            f"only {val_tokens:,} validation tokens (wanted {val_target:,}); "
            "increase max_docs or lower val_tokens"
        )
    if train_tokens < pool_tokens:
        raise RuntimeError(
            f"only {train_tokens:,} training tokens (wanted {pool_tokens:,}); "
            "increase max_docs or lower pool_tokens"
        )

    meta = {
        "dataset": dcfg["dataset"],
        "split": dcfg.get("split", "train"),
        "dataset_url": f"https://huggingface.co/datasets/{dcfg['dataset']}",
        "tokenizer": tokenizer_name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "shuffle_buffer": shuffle_buffer,
        "min_chars": min_chars,
        "max_chars": max_chars,
        "total_tokens": total_tokens,
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "total_chars": total_chars,
        "train_chars": train_chars,
        "val_chars": val_chars,
        "num_streamed_docs": num_docs,
        "num_kept_docs": num_train_docs + num_val_docs,
        "num_docs": num_train_docs + num_val_docs,
        "num_train_docs": num_train_docs,
        "num_val_docs": num_val_docs,
        "exact_duplicates_removed": duplicates,
        "natural_duplicate_rate": duplicates / max(1, num_docs),
        "kept_rate": (num_train_docs + num_val_docs) / max(1, num_docs),
        "skipped_short": skipped_short,
        "skipped_long": skipped_long,
        "bytes_per_token": total_chars / max(1, total_tokens),
        "train_bytes_per_token": train_chars / max(1, train_tokens),
        "val_bytes_per_token": val_chars / max(1, val_tokens),
        "tokens_file": tokens_path.name,
        "index_file": index_path.name,
        "elapsed_seconds": elapsed,
    }
    write_json(meta_path, meta)
    write_data_card(out_dir, meta)
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"[data] wrote {tokens_path} ({tokens_path.stat().st_size / 1e9:.2f} GB)")


def write_data_card(out_dir: Path, meta: dict) -> None:
    card = f"""# Data Card: OpenWebText (exact-deduplicated subset)

## 来源

- Dataset: `{meta['dataset']}`
- URL: {meta['dataset_url']}
- Split: `{meta['split']}`
- Tokenizer: `{meta['tokenizer']}`
- 生成时间: {meta['created_at']}

## 处理流程

1. 流式读取数据集，按 seed={meta['seed']} 打乱（buffer={meta['shuffle_buffer']}）。
2. 文本归一化：合并所有空白字符。
3. 文档级**精确去重**：对归一化文本取 BLAKE2b-128 哈希，保留首次出现的文档。
4. 过滤：长度 < {meta['min_chars']} 字符或 > {meta['max_chars']} 字符的文档丢弃。
5. 用 `{meta['tokenizer']}` BPE 分词，存为 uint16。
6. 前 {meta['val_tokens']:,} 个 token 作为验证集，其余作为训练池。

## 规模

| 项目 | 数值 |
|---|---:|
| 总 token | {meta['total_tokens']:,} |
| 训练池 token | {meta['train_tokens']:,} |
| 验证 token | {meta['val_tokens']:,} |
| 流式读取文档 | {meta['num_streamed_docs']:,} |
| 保留文档 | {meta['num_kept_docs']:,} |
| 训练文档 | {meta['num_train_docs']:,} |
| 验证文档 | {meta['num_val_docs']:,} |
| 精确重复删除 | {meta['exact_duplicates_removed']:,}（{meta['natural_duplicate_rate']:.2%}） |
| bytes / token | {meta['bytes_per_token']:.3f} |

## 用途

用于「固定 token 预算下文档级重复对小型 GPT 预训练的影响」实验的干净基座。
`make_conditions.py` 会在此基础上构造 0% / 25% / 50% 重复的训练集。

## 局限

- 只做精确去重，近重复（paraphrase、模板文本）仍可能存在。
- OpenWebText 是英文网页文本，结论不自动推广到中文或垂类语料。
- 验证集与训练集按文档切分，但同源网页仍可能有主题重叠。
"""
    (out_dir / "data_card.md").write_text(card, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--input-text", default=None, help="local .txt file or directory (offline smoke test)")
    args = parser.parse_args()
    build(args.config, args.input_text)


if __name__ == "__main__":
    main()
    # datasets/pyarrow can crash during interpreter finalization on some
    # Python 3.12 images; all files are already flushed, so exit cleanly.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
