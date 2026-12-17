#!/usr/bin/env bash
set -euo pipefail

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export TIKTOKEN_CACHE_DIR="${TIKTOKEN_CACHE_DIR:-$PWD/data/tiktoken_cache}"

python data/build_corpus.py --config configs/base.yaml
python data/make_conditions.py --config configs/base.yaml
python data/inspect_data.py --config configs/base.yaml --samples 1

for cond in dup000 dup025 dup050; do
  for seed in 1337 42; do
    echo "===== train ${cond} seed ${seed} ====="
    python train.py --config "configs/${cond}.yaml" --seed "${seed}"
    python eval.py \
      --ckpt "runs/${cond}/seed${seed}/best.pt" \
      --data data/processed/val.bin data/processed/val_dup050.bin data/processed/train_dup050.bin \
      --eval-iters 50
  done
done

python results/summarize.py
python results/plot_curves.py
python results/plot_final.py
echo "all done"
