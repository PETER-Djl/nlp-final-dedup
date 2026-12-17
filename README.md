# 固定 token 预算下文档级重复对小型 GPT 预训练的影响

CSC5051/CSC6052/MDS5110 NLP 期末项目（B3：复现一个模型结果并测试一个数据改动）。

## 研究问题

在模型、分词器、token 预算和优化器都相同的条件下，训练语料中的**文档级重复**会如何影响小型 GPT 的留出集语言建模性能？

- **基线**：1B token 中 0% 重复（完全去重）。
- **干预**：25% / 50% 的 token 来自重复文档。
- **复现目标**：Lee et al. (2021) *Deduplicating Training Data Makes Language Models Better* 的定性结论；nanoGPT 的 GPT-2 基线训练曲线。
- **扩展**：重复率的剂量–反应曲线，以及重复对记忆化的影响。

> 说明：我们不是从自然网页里“找”重复，而是从已精确去重的 OpenWebText 子集出发，**受控注入**重复文档。这样可以精确控制重复率，避免 MinHash 在 1B token 上运行数小时，同时把“重复”这一变量单独隔离出来。自然重复率会作为数据卡片的一部分报告。

## 实验设计

| 条件 | 唯一 token | 重复 token | 总 token | seeds |
|---|---:|---:|---:|---|
| `dup000` | 1.0B | 0 | 1.0B | 1337, 42 |
| `dup025` | 0.75B | 0.25B | 1.0B | 1337, 42 |
| `dup050` | 0.50B | 0.50B | 1.0B | 1337, 42 |

固定不变：GPT-2 结构（默认 60M 参数）、GPT-2 tokenizer、context 1024、AdamW、学习率 schedule、总 token 数、batch size、硬件。

主要指标：固定 10M token 干净留出集上的 cross-entropy loss / perplexity / bits-per-token。
辅助指标：吞吐（tokens/s）、GPU 小时、成本、重复文档的记忆化率（可选）。

## 目录结构

```
nlp-final-dedup/
  README.md
  AI_USAGE.md
  requirements.txt
  configs/
    base.yaml
    smoke.yaml
    dup000.yaml
    dup025.yaml
    dup050.yaml
  data/
    build_corpus.py      # 下载、精确去重、分词、切分 train/val
    make_conditions.py   # 构造 0/25/50% 重复的训练集
    inspect_data.py      # 检查 token 数、重复率、解码样例
  model/
    gpt.py               # nanoGPT 风格 GPT（MIT，注明出处）
  train.py
  eval.py
  utils.py
  scripts/
    setup_autodl.sh
    run_smoke.sh
    run_all.sh
  results/
```

## 环境

### AutoDL（推荐）

```bash
# 在 AutoDL 实例的 JupyterLab 终端中
cd /root/autodl-tmp
git clone <your-repo-url> nlp-final-dedup
cd nlp-final-dedup
bash scripts/setup_autodl.sh
```

`setup_autodl.sh` 只安装数据与绘图依赖，不会重装 AutoDL 自带的 PyTorch。

详细的注册、选卡、上传代码、tmux、取回结果和费用控制步骤见 [docs/AUTODL.md](docs/AUTODL.md)。

### 本地（只做写作/画图）

Windows 本地 PyTorch 的 CUDA DLL 和 `datasets` 依赖的 `xxhash` DLL 都可能被 Smart App Control 拦截（`WinError 4551`）。因此：

- **数据下载、去重、训练、评估全部在 AutoDL Linux 上跑。**
- 本地只做：写报告、做海报、用 `results/plot_curves.py` 画图（numpy/pandas/matplotlib 可用）。
- 如果只想在本地验证数据管线逻辑，用离线合成文本，不下载 OpenWebText：

```bash
pip install numpy tiktoken pyyaml tqdm pandas matplotlib
python scripts/make_sample.py
python data/build_corpus.py --config configs/smoke_local.yaml
python data/make_conditions.py --config configs/smoke_local.yaml --no-sha
python data/inspect_data.py --config configs/smoke_local.yaml
```

## 数据准备

```bash
# 1. 下载 OpenWebText，精确去重，分词，切分 train/val
python data/build_corpus.py --config configs/base.yaml

# 2. 构造 dup000 / dup025 / dup050 三个训练集
python data/make_conditions.py --config configs/base.yaml

# 3. 检查
python data/inspect_data.py --data-dir data/processed
```

输出在 `data/processed/`：

- `tokens.bin` / `index.jsonl`：去重后的全部文档（uint16 token）。
- `train_dup000.bin`、`train_dup025.bin`、`train_dup050.bin`：三个 1B token 训练集。
- `val.bin`：10M token 干净留出集。
- `conditions.json`、`meta.json`、`data_card.md`：数据卡片与统计。

## 训练

```bash
# smoke test（几分钟）
python train.py --config configs/smoke.yaml

# 正式实验（每个条件 × 2 seeds）
python train.py --config configs/dup000.yaml --seed 1337
python train.py --config configs/dup000.yaml --seed 42
python train.py --config configs/dup025.yaml --seed 1337
python train.py --config configs/dup025.yaml --seed 42
python train.py --config configs/dup050.yaml --seed 1337
python train.py --config configs/dup050.yaml --seed 42
```

建议放在 `tmux` 里跑：

```bash
tmux new -s train
bash scripts/run_all.sh
# Ctrl+B 然后 D 退出，tmux attach -t train 回来
```

## 评估

```bash
python eval.py --ckpt runs/dup000_seed1337/latest.pt --data data/processed/val.bin
```

结果写入 `results/eval_*.json`。汇总和画图：

```bash
python results/summarize.py     # results/summary.csv
python results/plot_curves.py   # results/loss_curves.png / .pdf
python results/plot_final.py    # results/final_val_loss.png / .pdf / .csv
```

## 复现清单

- [ ] `README.md` 含环境、数据、训练、评估命令
- [ ] `meta.json` 记录数据集版本、tokenizer、token 数、去重方法
- [ ] `conditions.json` 记录三个条件的唯一/重复 token 数与文件哈希
- [ ] 每个 run 的 `config.yaml`、`metrics.csv`、`latest.pt`、`best.pt`
- [ ] 评估脚本可重跑，输出 JSON
- [ ] 报告附生成式 AI 使用说明

## 注意

- 本地 Windows 的 PyTorch 被 Smart App Control 拦截，训练统一在 AutoDL Linux 上跑。
- 报告中的 AI 使用说明只需写**实质性使用**（代码骨架、数据管线、调试、写作润色），不需要逐行标注。
- 本项目代码基于 nanoGPT（MIT License，https://github.com/karpathy/nanoGPT）。
