# 报告与海报提纲

结果出来后把 `[ ]` 里的数字填上。正文最多 6 页。

## 标题

**固定 token 预算下文档级重复对小型 GPT 预训练的影响：一次受控复现**

英文：*The Effect of Document-Level Duplication on Small GPT Pretraining at a Fixed Token Budget: A Controlled Replication*

## 摘要与引言

- 一句话问题：在固定算力/ token 预算下，训练语料中的重复文档是否真的损害语言建模？
- 一句话方法：从精确去重的 OpenWebText 出发，构造 0% / 25% / 50% 重复的三个 1B-token 训练集，训练同一个 60M GPT。
- 一句话结果：50% 重复使干净留出集 loss 从 `[ ]` 升到 `[ ]`（`[+/-]`），25% 重复为 `[ ]`。
- 一个局限：重复是受控注入的精确重复，不能完全代表自然网页中的近重复。

## 相关工作（3–6 篇）

1. Lee et al. (2021), *Deduplicating Training Data Makes Language Models Better* — 去重改善 LM，本文的复现目标。
2. Radford et al. (2019), *GPT-2* — 模型结构与训练配方。
3. Karpathy, *nanoGPT* — 本文代码起点。
4. Penedo et al. (2024), *FineWeb* / *FineWeb-Edu* — 数据质量过滤与大规模数据管线。
5. Hoffmann et al. (2022), *Chinchilla* — token/参数预算的 scaling 视角。
6. 可选：Hernandez et al. (2022), *Scaling Laws and Interpretability of Learning from Repeated Data* — 重复数据与 scaling。

## 方法

- 数据：OpenWebText，流式读取，文本归一化，文档级精确去重（BLAKE2b-128）。
- 验证集：10M token，文档级留出，训练中不出现。
- 条件：
  - `dup000`：1B 唯一 token。
  - `dup025`：750M 唯一 + 250M 重复。
  - `dup050`：500M 唯一 + 500M 重复。
- 唯一文档是嵌套前缀；重复文档从同一前缀有放回采样。
- 模型：GPT-2 风格，8 层 / 8 头 / 576 维，约 60M 参数，context 1024。
- 训练：AdamW，lr 6e-4，cosine，warmup 20M token，batch 0.5M token/step，bf16，2 seeds。
- 评测：干净 `val.bin`、50% 重复 `val_dup050.bin`、训练窗口 `train_dup050.bin`（记忆化探针）。

**复现声明**：我们复现的是 Lee et al. (2021) 的定性结论——去重改善留出集语言建模——而不是某个具体数字。由于模型缩小到 60M、预算缩小到 1B token，绝对 loss 不能与论文直接比较；报告里要明确写这一点。

## 评估

| 项目 | 设置 |
|---|---|
| 指标 | cross-entropy loss, perplexity, bits/token |
| 留出集 | 10M token 干净验证集 |
| seeds | 1337, 42 |
| 硬件 | AutoDL RTX 4090 24GB |
| 成本 | `[ ]` GPU 小时，约 ¥`[ ]` |

## 结果（图）

1. **主图**：验证 loss vs 训练 token（三条线，均值 ± 范围）。`results/loss_curves.png`
2. **终点图**：最终 val loss 柱状图 + 两个 seed 的点。`results/final_val_loss.png`
3. **表**：每个条件 / seed 的 final val loss、PPL、bits/token、GPU 小时。
4. **可选**：训练窗口 loss vs 干净 val loss 的差距（记忆化）。`results/summary.csv`

写作时注意：

- 报均值时同时报两个 seed 的具体值，不要只报一个数。
- 如果 25% 和 50% 的差距不单调，如实写，不要硬解释。
- 如果效应很小，标题可以改成“重复在 1B token / 60M 规模下影响有限”，并讨论 scale。

## 失败与局限

- 合成精确重复 vs 自然近重复：后者更常见，但更难控制。
- 60M / 1B token 是小规模，结论不一定外推到 1B+ 模型。
- 只有 2 个 seed，无法做强统计检验。
- 英文 OpenWebText，不覆盖中文/垂类。
- 没有做 MinHash 近重复；这是未来工作。

## 贡献说明

单人项目：本人负责实验设计、数据管线运行、训练监控、结果分析、报告与海报。AI 辅助见下。

## 生成式 AI 使用说明

> 本项目使用生成式 AI（OpenCode / DeepSeek）辅助完成代码骨架、数据下载与去重脚本、训练循环和调试；实验设计、运行、结果核对与报告撰写由本人完成。所有 AI 生成的代码均经本人阅读、修改并在本地及租用 GPU 上验证。AI 还用于报告文字润色和图表脚本编写。实验数据、图表和结论由本人负责核对。

按实际情况修改，不要夸大也不要漏掉核心代码/数据管线。

## 海报（4 分钟）

| 时间 | 内容 |
|---|---|
| 0:00–0:45 | 问题：固定预算下，重复数据是不是“免费的午餐”？ |
| 0:45–1:30 | 方法：三个条件、同一个模型、同一 token 预算；一张流程图 |
| 1:30–3:00 | 结果：主曲线 + 终点柱状图；说清 0/25/50% 的差距 |
| 3:00–3:30 | 解释：为什么会这样；重复如何影响有效数据量 |
| 3:30–4:00 | 局限 + 一句话结论 |

海报只放：问题、基线、主结果、一个局限。不要把整篇报告搬上去。
