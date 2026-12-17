"""
Evaluate a checkpoint on one or more token files.

Example:
  python eval.py --ckpt runs/dup000/seed1337/best.pt \
      --data data/processed/val.bin data/processed/val_dup050.bin
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from model.gpt import GPT, GPTConfig
from utils import ensure_dir, read_json, write_json


def get_batch(
    data: np.memmap,
    batch_size: int,
    block_size: int,
    device: torch.device,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = len(data) - block_size - 1
    if max_start <= 0:
        raise ValueError(f"data too short: {len(data)} tokens")
    ix = torch.randint(max_start, (batch_size,), generator=generator)
    x = torch.stack(
        [torch.from_numpy(np.array(data[i : i + block_size], dtype=np.int64)) for i in ix]
    )
    y = torch.stack(
        [torch.from_numpy(np.array(data[i + 1 : i + 1 + block_size], dtype=np.int64)) for i in ix]
    )
    return x.to(device), y.to(device)


@torch.no_grad()
def evaluate(
    model: GPT,
    data_path: Path,
    batch_size: int,
    block_size: int,
    device: torch.device,
    ctx,
    eval_iters: int,
) -> dict:
    data = np.memmap(data_path, dtype=np.uint16, mode="r")
    gen = torch.Generator(device="cpu").manual_seed(1234)
    model.eval()
    losses = []
    for _ in range(eval_iters):
        x, y = get_batch(data, batch_size, block_size, device, gen)
        with ctx:
            _, loss = model(x, y)
        losses.append(loss.item())
    loss = sum(losses) / len(losses)
    return {
        "file": str(data_path),
        "tokens": int(len(data)),
        "eval_iters": eval_iters,
        "batch_size": batch_size,
        "block_size": block_size,
        "loss": loss,
        "perplexity": math.exp(min(loss, 20)),
        "bits_per_token": loss / math.log(2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-iters", type=int, default=50)
    parser.add_argument("--out", default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model_args = ckpt["model_args"]
    cfg = GPTConfig(**model_args)
    model = GPT(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    ptdtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    ctx = (
        torch.autocast(device_type="cuda", dtype=ptdtype)
        if device.type == "cuda"
        else contextlib.nullcontext()
    )

    # bytes/token for bits-per-byte; best effort
    meta_path = Path(args.data[0]).parent / "meta.json"
    bytes_per_token = None
    if meta_path.exists():
        meta = read_json(meta_path)
        bytes_per_token = meta.get("val_bytes_per_token") or meta.get("bytes_per_token")

    results = []
    for data_path in args.data:
        r = evaluate(
            model,
            Path(data_path),
            args.batch_size,
            cfg.block_size,
            device,
            ctx,
            args.eval_iters,
        )
        if bytes_per_token:
            r["bits_per_byte"] = r["bits_per_token"] / bytes_per_token
        results.append(r)
        print(
            f"{Path(data_path).name:>20} | loss {r['loss']:.4f} | "
            f"ppl {r['perplexity']:.2f} | bits/token {r['bits_per_token']:.4f}"
        )

    out = args.out
    if out is None:
        ckpt_path = Path(args.ckpt)
        run_name = f"{ckpt_path.parent.parent.name}_{ckpt_path.parent.name}"
        data_name = Path(args.data[0]).stem
        out = f"results/eval_{run_name}_{data_name}.json"
    ensure_dir(Path(out).parent)
    payload = {
        "checkpoint": str(args.ckpt),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_args": model_args,
        "results": results,
    }
    write_json(out, payload)
    print(f"[eval] wrote {out}")


if __name__ == "__main__":
    main()
