# 固定 token 预算下文档级重复对小型 GPT 预训练的影响

CSC5051/CSC6052/MDS5110 NLP 期末项目（B3：复现一个模型结果并测试一个数据改动）。

- **GitHub**: <https://github.com/PETER-Djl/nlp-final-dedup>
- **最终海报**: `poster/poster_template_portrait_v3.pdf`
- **报告草稿**: `report/REPORT_EN.md` / `report/overleaf/main.tex`（Overleaf 包：`report_overleaf.zip`）

## 研究问题

在模型、分词器、token 预算和优化器都相同的条件下，训练语料中的**文档级重复**会如何影响小型 GPT 的留出集语言建模性能？

- **基线**：1B token 中 0% 重复（完全去重）。
- **干预**：25% / 50% 的 token 来自重复文档。
- **复现目标**：Lee et al. (2021) *Deduplicating Training Data Makes Language Models Better* 的定性结论；nanoGPT 的 GPT-2 基线训练曲线。
- **扩展**：重复率的剂量–反应曲线，以及重复对记忆化的影响。

> 说明：我们不是从自然网页里“找”重复，而是从已精确去重的 OpenWebText 子集出发，**受控注入**重复文档。这样可以精确控制重复率，避免 MinHash 在 1B token 上运行数小时，同时把“重复”这一变量单独隔离出来。自然重复率是 0.00%，见 `results/meta/data_card.md`。

## 最终结果

50-batch 评估、2 个 seed：

| 重复率 | seed 1337 | seed 42 | 平均 val loss | seed 范围 | 相对 0% |
|---|---:|---:|---:|---:|---:|
| 0% | 4.0055 | 3.9855 | **3.9955** | 3.9855–4.0055 | — |
| 25% | 3.9953 | 4.0036 | **3.9995** | 3.9953–4.0036 | +0.0040（0.10%） |
| 50% | 3.9969 | 4.0204 | **4.0086** | 3.9969–4.0204 | **+0.0132（0.33%）** |

- 训练曲线几乎完全重合；50% 条件在差值图中始终略高（约 +0.005–0.02 nats），25% 在噪声内。
- 0% 的 seed 范围是 0.0200 nats，比 0%–50% 的均值差 0.0132 还大：不能宣称统计显著。
- 重复训练窗口与留出集的 loss 差约 0.004–0.006 nats，没有看到强记忆化。
- 结论（限定在 60M / 1B token、英文 OpenWebText、精确重复）：**重复是二阶效应；500M 唯一 token 对这个模型已经够用，容量/训练预算才是主要约束。** 精确重复容易拟合，自然近重复可能更伤，所以这是真实重复危害的下界。

## 实验设计

| 条件 | 唯一 token | 重复 token | 总 token | seeds |
|---|---:|---:|---:|---|
| `dup000` | 1.0B | 0 | 1.0B | 1337, 42 |
| `dup025` | 0.75B | 0.25B | 1.0B | 1337, 42 |
| `dup050` | 0.50B | 0.50B | 1.0B | 1337, 42 |

- **数据**：OpenWebText，1,116,255 篇文档、1,210,001,791 GPT-2 token；精确去重删除 0 个重复（0.00%）；10M 留出 token。
- **嵌套前缀**：唯一文档按固定随机顺序排列；50% 用前 0.5B、25% 用前 0.75B、0% 用全部 1.0B；重复文档从同一前缀有放回采样。
- **模型**：60M GPT-2 style，8 层 / 8 头 / 576 维，context 1024，vocab 50,304，tied embeddings。
- **训练**：1B token；batch 0.5M tokens/step；约 1,907 steps；AdamW，lr 6e-4，warmup 20M tokens，cosine 到 6e-5，weight decay 0.1，grad clip 1.0，bf16；seed 1337 和 42。
- **硬件/成本**：1× RTX 4090D（24GB）；6 个 run 约 24 GPU 小时；约 CNY 45。
- **评估**：10M 干净留出 token，50 batches × 16 × 1024 ≈ 82 万 token；指标为 cross-entropy loss / perplexity / bits-per-token。

## 仓库结构

```
nlp-final-dedup/
  README.md
  AI_USAGE.md
  requirements.txt
  configs/                  # base / smoke / dup000 / dup025 / dup050 (+ 124M 可选配置)
  data/
    build_corpus.py         # 下载、精确去重、分词、切分 train/val
    make_conditions.py      # 构造 0/25/50% 重复的训练集
    inspect_data.py
    tiktoken_cache/         # 离线 GPT-2 tokenizer 缓存
  model/gpt.py              # nanoGPT 风格 GPT（MIT，注明出处）
  train.py / eval.py / utils.py
  scripts/
    setup_autodl.sh / run_smoke.sh / run_all.sh / make_sample.py
  results/
    metrics/                # 最终每次 run 的 metrics.csv、summary.csv、final_val_loss_eval.csv
    meta/                   # conditions.json、data_card.md
    plot_curves.py / plot_final.py / plot_final_eval.py / plot_main.py / plot_method*.py / plot_conditions.py
  poster/                   # 最终海报 HTML/PDF、图、讲稿、答辩问答
  report/                   # 报告 Markdown / LaTeX 草稿
```

## 环境

### AutoDL（训练）

```bash
cd /root/autodl-tmp
git clone https://github.com/PETER-Djl/nlp-final-dedup.git
cd nlp-final-dedup
bash scripts/setup_autodl.sh
```

`setup_autodl.sh` 只安装数据/绘图依赖，不重装 AutoDL 自带的 PyTorch；并设置 `HF_ENDPOINT=https://hf-mirror.com` 和 `TIKTOKEN_CACHE_DIR=$PWD/data/tiktoken_cache`。

### 本地（只做写作/画图）

Windows 本地 PyTorch 的 CUDA DLL 和 `datasets` 依赖的 `xxhash` DLL 可能被 Smart App Control 拦截（`WinError 4551`），所以：

- **数据下载、去重、训练、评估全部在 AutoDL Linux 上跑。**
- 本地只做：写报告、做海报、画图（numpy/pandas/matplotlib 可用）。
- 本地验证数据管线逻辑（离线合成文本）：

```bash
pip install numpy tiktoken pyyaml tqdm pandas matplotlib
python scripts/make_sample.py
python data/build_corpus.py --config configs/smoke_local.yaml
python data/make_conditions.py --config configs/smoke_local.yaml --no-sha
python data/inspect_data.py --config configs/smoke_local.yaml
```

## 复现步骤

```bash
# 1. 数据：下载 OpenWebText、精确去重、分词、切分
python data/build_corpus.py --config configs/base.yaml
python data/make_conditions.py --config configs/base.yaml
python data/inspect_data.py --config configs/base.yaml --samples 1

# 2. 训练：3 条件 × 2 seeds（建议 tmux）
python train.py --config configs/dup000.yaml --seed 1337
python train.py --config configs/dup000.yaml --seed 42
python train.py --config configs/dup025.yaml --seed 1337
python train.py --config configs/dup025.yaml --seed 42
python train.py --config configs/dup050.yaml --seed 1337
python train.py --config configs/dup050.yaml --seed 42

# 3. 评估
python eval.py --ckpt runs/dup000/seed1337/best.pt \
  --data data/processed/val.bin data/processed/val_dup050.bin data/processed/train_dup050.bin \
  --eval-iters 50

# 4. 汇总/画图
python results/summarize.py
python results/plot_main.py --runs-dir runs
python results/plot_final_eval.py --summary results/summary.csv
```

也可以直接用 `bash scripts/run_all.sh` 跑完整流程（数据 → 6 次训练 → 评估 → 画图）。

**大文件说明**：`data/processed/`（约 9GB 的 token 文件）和模型 checkpoint 不放进 Git；按上面的脚本可从公开的 OpenWebText 重新生成。最终 metrics 已放在 `results/metrics/`，数据卡片与条件统计在 `results/meta/`，最终图在 `poster/figures/`。

## 复现清单

- [x] `README.md` 含环境、数据、训练、评估命令
- [x] `results/meta/data_card.md` 记录数据集、tokenizer、token 数、去重方法、自然重复率
- [x] `results/meta/conditions.json` 记录三个条件的唯一/重复 token 数
- [x] `results/metrics/` 包含 6 个 run 的 `metrics.csv`、`summary.csv`、最终 50-batch eval CSV
- [x] 评估脚本可重跑，输出 JSON（见 `eval.py`）
- [x] 最终海报和报告草稿在仓库中（`poster/`、`report/`）
- [x] 报告含贡献说明和生成式 AI 使用说明

## 生成式 AI 使用

代码脚手架、数据管线实现、调试、绘图脚本、海报/报告文字有生成式 AI（OpenCode / DeepSeek）辅助；实验设计、训练运行、结果核对和最终声明由本人负责。详见 `AI_USAGE.md` 和报告中的 AI 使用说明。

## 注意

- 本项目代码基于 nanoGPT（MIT License，<https://github.com/karpathy/nanoGPT>）。
- 本地 Windows 的 PyTorch 被 Smart App Control 拦截，训练统一在 AutoDL Linux 上跑。
