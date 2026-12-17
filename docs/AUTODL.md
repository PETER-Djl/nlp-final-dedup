# AutoDL 租卡与运行指南

这份指南按“第一次租 GPU”的流程写。目标是用 **RTX 4090 24GB** 跑完 B3 的数据准备和 6 次训练，预算控制在 ¥100 左右。

## 0. 准备

- AutoDL 账号（手机号注册，需实名认证）
- 支付宝/微信充值 ¥100–150
- 项目压缩包 `nlp-final-dedup.zip`（或 GitHub 仓库地址）

## 1. 注册与充值

1. 打开 <https://www.autodl.com>，注册并登录。
2. 完成实名认证（按页面提示，通常用支付宝/微信）。
3. 充值 ¥100–150。实际预计花 ¥50–90，留出重跑余量。

## 2. 创建实例

1. 进入“算力市场”。
2. 选 **RTX 4090 24GB**（不要选 A100，贵且用不上）。
3. 地区选当前有卡、价格较低的区域。
4. 镜像选 **PyTorch 2.x + CUDA 12.x + Python 3.10** 的基础镜像。
5. 数据盘开 **50GB**（训练数据 + checkpoint 大约 15–20GB）。
6. 创建并启动实例。

> 只配置环境、不训练时，可以用“无卡模式”，费用很低。

## 3. 连接实例

启动后，在“容器实例”页面点 **JupyterLab**。打开一个 Terminal。

所有训练数据放在数据盘：

```bash
cd /root/autodl-tmp
```

## 4. 上传代码

### 方式 A：上传 zip（最简单）

在 JupyterLab 左侧文件浏览器进入 `/root/autodl-tmp`，把 `nlp-final-dedup.zip` 拖进去，然后：

```bash
cd /root/autodl-tmp
unzip -q nlp-final-dedup.zip
cd nlp-final-dedup
```

### 方式 B：Git clone

```bash
cd /root/autodl-tmp
git clone <your-repo-url> nlp-final-dedup
cd nlp-final-dedup
```

## 5. 安装依赖

```bash
bash scripts/setup_autodl.sh
```

这个脚本会：

- 检查 PyTorch 和 CUDA 是否可用
- 安装 `numpy / tiktoken / datasets / pyyaml / tqdm / matplotlib / pandas`
- 验证 GPT-2 tokenizer

> 项目里已经带了 `data/tiktoken_cache/`，正常情况下不需要从 OpenAI 下载 tokenizer。

## 6. 先跑 smoke test

```bash
bash scripts/run_smoke.sh
```

它会下载约 2M token 的 OpenWebText 子集，构造 0%/50% 重复条件，训练 20 步，评估一次。预计几分钟，花费不到 ¥1。

看到 `[eval] wrote results/eval_...json` 就说明链路通了。

## 7. 跑正式实验

```bash
tmux new -s train
bash scripts/run_all.sh
```

- 按 `Ctrl+B`，再按 `D` 退出 tmux；训练继续跑。
- 回来查看：`tmux attach -t train`
- 6 次训练（3 条件 × 2 seeds）大约 15–30 小时，取决于吞吐。

如果中途断了，单个实验可以续跑：

```bash
python train.py --config configs/dup000.yaml --seed 1337 --resume
```

### 可选：第三个 seed

如果时间允许，给每个条件加一个 seed 7，图表会自动显示三个点：

```bash
for cond in dup000 dup025 dup050; do
  python train.py --config "configs/${cond}.yaml" --seed 7
  python eval.py --ckpt "runs/${cond}/seed7/best.pt" \
    --data data/processed/val.bin data/processed/val_dup050.bin data/processed/train_dup050.bin \
    --eval-iters 50
done
```

### 可选：124M 确认实验

主实验（60M）跑完、预算还有余量时，可以加两个 124M run 作为规模确认：

```bash
python train.py --config configs/dup000_124m.yaml --seed 1337
python train.py --config configs/dup050_124m.yaml --seed 1337
```

这两个 run 大约各 6–10 小时，预算约 ¥30–50。**不是必须**，主实验优先。

## 8. 取回结果

需要下载的文件：

```text
runs/*/seed*/metrics.csv
runs/*/seed*/best.pt          # 可选，文件较大
results/*.json
results/loss_curves.png
data/processed/conditions.json
data/processed/data_card.md
```

在 JupyterLab 文件浏览器里右键下载，或用 SFTP。

报告和海报只需要 `metrics.csv`、`results/*.json` 和曲线图，不一定要把 checkpoint 下回来。

## 9. 关机

实验结束后，在 AutoDL 控制台点 **关机**。只关 JupyterLab 页面不会停止 GPU 计费。数据盘会保留，费用很低。

## 10. 常见问题

| 问题 | 处理 |
|---|---|
| `CUDA out of memory` | 把 `configs/*.yaml` 里的 `train.batch_size` 从 16 降到 8，或把 `block_size` 从 1024 降到 512 |
| OpenWebText 下载慢 | 确认 `HF_ENDPOINT=https://hf-mirror.com`；脚本已默认设置。如果镜像不可用，试 `export HF_ENDPOINT=https://huggingface.co` |
| `tiktoken` 下载失败 | 确认 `TIKTOKEN_CACHE_DIR=$PWD/data/tiktoken_cache`；项目已带缓存 |
| 磁盘满 | 删除旧 `runs/` 或 `data/processed/` 里不需要的文件；数据盘 50GB 一般够 |
| 训练中断 | `python train.py ... --resume` |
| 找不到 `best.pt` | 用同目录的 `latest.pt` |
| 想看 GPU 使用率 | `nvidia-smi -l 1` |

## 11. 费用控制

- 4090 约 ¥2–3/小时。
- 数据准备 + 6 次训练 + 调试，预计 20–30 小时。
- 预算 ¥100–150 足够；实际大概率 ¥50–90。
- 不在训练时立刻关机；用“无卡模式”做数据检查。
