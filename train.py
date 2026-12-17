"""
Train a small GPT on one condition.

Example:
  python train.py --config configs/dup000.yaml --seed 1337
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import yaml

from model.gpt import GPT, GPTConfig
from utils import ensure_dir, get_lr, load_config, resolve_dtype, set_seed


def get_batch(
    data: np.memmap,
    batch_size: int,
    block_size: int,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = len(data) - block_size - 1
    if max_start <= 0:
        raise ValueError("data is shorter than block_size")
    ix = torch.randint(max_start, (batch_size,), generator=generator)
    x = torch.stack(
        [torch.from_numpy(np.array(data[i : i + block_size], dtype=np.int64)) for i in ix]
    )
    y = torch.stack(
        [torch.from_numpy(np.array(data[i + 1 : i + 1 + block_size], dtype=np.int64)) for i in ix]
    )
    if device.type == "cuda":
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
    return x, y


@torch.no_grad()
def estimate_loss(
    model: GPT,
    data: np.memmap,
    batch_size: int,
    block_size: int,
    device: torch.device,
    ctx,
    eval_iters: int,
    generator: torch.Generator,
) -> float:
    model.eval()
    losses = torch.zeros(eval_iters)
    for k in range(eval_iters):
        x, y = get_batch(data, batch_size, block_size, device, generator)
        with ctx:
            _, loss = model(x, y)
        losses[k] = loss.item()
    model.train()
    return losses.mean().item()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(args.seed if args.seed is not None else cfg["train"].get("seed", 1337))
    set_seed(seed)

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_type = "cuda" if device.type == "cuda" else "cpu"
    print(f"[train] device={device}, seed={seed}")

    if device_type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    mcfg = GPTConfig(**cfg["model"])
    model = GPT(mcfg).to(device)
    print(f"[train] params={model.num_params() / 1e6:.2f}M, block_size={mcfg.block_size}")

    tcfg = cfg["train"]
    batch_size = int(tcfg["batch_size"])
    grad_accum = int(tcfg["grad_accum"])
    block_size = int(mcfg.block_size)
    max_tokens = int(tcfg["max_tokens"])
    tokens_per_step = batch_size * grad_accum * block_size
    max_steps = max(1, max_tokens // tokens_per_step)
    if args.max_steps is not None:
        max_steps = min(max_steps, args.max_steps)
    warmup_steps = max(1, int(tcfg["warmup_tokens"]) // tokens_per_step)
    lr = float(tcfg["lr"])
    min_lr = float(tcfg["min_lr"])

    optimizer = model.configure_optimizers(
        weight_decay=float(tcfg["weight_decay"]),
        learning_rate=lr,
        betas=(float(tcfg["beta1"]), float(tcfg["beta2"])),
        device_type=device_type,
    )
    ptdtype = resolve_dtype(tcfg.get("dtype", "bfloat16")) if device_type == "cuda" else torch.float32
    autocast_enabled = device_type == "cuda" and ptdtype != torch.float32
    ctx = (
        torch.autocast(device_type=device_type, dtype=ptdtype, enabled=autocast_enabled)
        if device_type == "cuda"
        else contextlib.nullcontext()
    )
    scaler_enabled = device_type == "cuda" and ptdtype == torch.float16
    try:
        scaler = torch.amp.GradScaler(device_type, enabled=scaler_enabled)
    except (TypeError, AttributeError):
        scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)

    train_path = Path(cfg["data"]["train_file"])
    val_path = Path(cfg["data"]["output_dir"]) / "val.bin"
    if not train_path.exists():
        raise FileNotFoundError(train_path)
    if not val_path.exists():
        raise FileNotFoundError(val_path)
    train_data = np.memmap(train_path, dtype=np.uint16, mode="r")
    val_data = np.memmap(val_path, dtype=np.uint16, mode="r")
    print(f"[train] train tokens={len(train_data):,}, val tokens={len(val_data):,}")

    out_dir = ensure_dir(Path(tcfg["out_dir"]) / f"seed{seed}")
    with open(out_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)

    start_step = 0
    tokens_seen = 0
    best_val = float("inf")
    latest_path = out_dir / "latest.pt"
    if args.resume and latest_path.exists():
        print(f"[train] resuming from {latest_path}")
        ckpt = torch.load(latest_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        start_step = int(ckpt["step"]) + 1
        tokens_seen = int(ckpt["tokens_seen"])
        best_val = float(ckpt.get("best_val", float("inf")))
        print(f"[train] resume at step={start_step}, tokens={tokens_seen:,}")

    metrics_path = out_dir / "metrics.csv"
    metrics_mode = "a" if args.resume and metrics_path.exists() else "w"
    metrics_file = open(metrics_path, metrics_mode, newline="", encoding="utf-8")
    writer = csv.writer(metrics_file)
    if metrics_mode == "w" or metrics_path.stat().st_size == 0:
        writer.writerow(
            ["step", "tokens_seen", "train_loss", "val_loss", "lr", "tokens_per_sec", "elapsed_sec"]
        )

    eval_interval = max(1, int(tcfg["eval_interval"]) // tokens_per_step)
    ckpt_interval = max(1, int(tcfg["ckpt_interval"]) // tokens_per_step)
    log_interval = max(1, int(tcfg["log_interval"]))
    eval_iters = int(tcfg["eval_iters"])
    grad_clip = float(tcfg["grad_clip"])
    val_gen = torch.Generator(device="cpu").manual_seed(1234)

    model.train()
    t0 = time.time()
    tokens_at_start = tokens_seen
    last_train_loss = float("nan")

    def save_checkpoint(step: int, is_best: bool) -> None:
        ckpt = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "model_args": asdict(model.config),
            "train_config": tcfg,
            "step": step,
            "tokens_seen": tokens_seen,
            "best_val": best_val,
            "seed": seed,
        }
        torch.save(ckpt, latest_path)
        if is_best:
            torch.save(ckpt, out_dir / "best.pt")

    for step in range(start_step, max_steps):
        lr_now = get_lr(step, warmup_steps, max_steps, lr, min_lr)
        for group in optimizer.param_groups:
            group["lr"] = lr_now

        optimizer.zero_grad(set_to_none=True)
        train_loss = 0.0
        for _ in range(grad_accum):
            x, y = get_batch(train_data, batch_size, block_size, device)
            with ctx:
                _, loss = model(x, y)
                loss = loss / grad_accum
            scaler.scale(loss).backward()
            train_loss += loss.item() * grad_accum

        if grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        tokens_seen += tokens_per_step
        last_train_loss = train_loss / grad_accum

        if step % log_interval == 0:
            elapsed = time.time() - t0
            tps = (tokens_seen - tokens_at_start) / max(1e-9, elapsed)
            print(
                f"step {step:5d}/{max_steps} | tokens {tokens_seen / 1e9:.3f}B | "
                f"loss {last_train_loss:.4f} | lr {lr_now:.2e} | {tps / 1e3:.1f}k tok/s"
            )
            writer.writerow(
                [step, tokens_seen, f"{last_train_loss:.6f}", "", f"{lr_now:.8f}", f"{tps:.2f}", f"{elapsed:.1f}"]
            )
            metrics_file.flush()

        if (step + 1) % eval_interval == 0 or step == max_steps - 1:
            val_loss = estimate_loss(
                model, val_data, batch_size, block_size, device, ctx, eval_iters, val_gen
            )
            is_best = val_loss < best_val
            if is_best:
                best_val = val_loss
            elapsed = time.time() - t0
            tps = (tokens_seen - tokens_at_start) / max(1e-9, elapsed)
            print(
                f"  [eval] step {step} | tokens {tokens_seen / 1e9:.3f}B | "
                f"val_loss {val_loss:.4f} | val_ppl {math.exp(min(val_loss, 20)):.2f}"
            )
            writer.writerow(
                [step, tokens_seen, f"{last_train_loss:.6f}", f"{val_loss:.6f}", f"{lr_now:.8f}", f"{tps:.2f}", f"{elapsed:.1f}"]
            )
            metrics_file.flush()
            save_checkpoint(step, is_best)

        elif (step + 1) % ckpt_interval == 0:
            save_checkpoint(step, False)

    save_checkpoint(max_steps - 1, False)
    metrics_file.close()
    print(f"[train] done. best val loss={best_val:.4f}, out={out_dir}")


if __name__ == "__main__":
    main()
