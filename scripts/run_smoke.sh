#!/usr/bin/env bash
set -euo pipefail

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export TIKTOKEN_CACHE_DIR="${TIKTOKEN_CACHE_DIR:-$PWD/data/tiktoken_cache}"

python data/build_corpus.py --config configs/smoke.yaml
python data/make_conditions.py --config configs/smoke.yaml --no-sha
python data/inspect_data.py --config configs/smoke.yaml --samples 1
python train.py --config configs/smoke.yaml --max-steps 20
python eval.py --ckpt runs/smoke/seed1337/latest.pt --data data/smoke/val.bin --eval-iters 5
