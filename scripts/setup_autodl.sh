#!/usr/bin/env bash
set -euo pipefail

# Run inside an AutoDL instance, from the repo root.
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export TIKTOKEN_CACHE_DIR="${TIKTOKEN_CACHE_DIR:-$PWD/data/tiktoken_cache}"
mkdir -p "$TIKTOKEN_CACHE_DIR"

python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
    print("bf16:", torch.cuda.is_bf16_supported())
PY

pip install -r requirements.txt

python - <<'PY'
import tiktoken
enc = tiktoken.get_encoding("gpt2")
print("tiktoken gpt2 ok, vocab:", enc.n_vocab)
PY

echo "setup done"
