# jev-latent-loop

判别式多模态决策模型上的**算力分配**研究：在答案位置读选项字母的 logits（不生成自由文本），
比较"宽度"（PPLT：K 个 prefill slot）与"深度"（AWLT：隐层回灌 + 视觉门控）两种分配方式。

- 评测集：MMMU validation，900 题（847 多选 + 53 开放）
- 训练集：MMMU **test** 分片 9,511 条（排除 4 条后实际 9,507），与评测集 id 无交集
- 底座：Qwen3-VL-2B-Instruct（当前）、Qwen2.5-VL-3B-Instruct（历史对照）
- 硬件：8×RTX 4090 24 GB，DDP + LoRA

## 当前进度

| 阶段 | 内容 | 状态 |
|---|---|---|
| ① 评测基线 | 用 MMMU 官方脚本复现底座分数 | **已完成**（Qwen3-VL-2B） |
| ② JEV 式基线（E1） | 单次前向 + 答案位置字母 CE + LoRA r=16 | **进行中**（2.5 上有结果，换底座后需重做） |
| ③ PPLT / AWLT | (K, R) 网格探索 | 未开始 |

## 关键结果

**评测复现**（官方脚本，900 题 Overall）

| 模型 | 我们 | 官方 | 差 |
|---|---|---|---|
| Qwen3-VL-2B-Instruct | **50.67%** | 54 | −3.33pp |
| Qwen2.5-VL-3B-Instruct | 41.11% | 53.1 | −11.99pp |

**E1 相对基线**（Qwen2.5-VL-3B，选项位置 logits 读法，单种子 s2）

| 数据集 | base | E1 | Δ |
|---|---|---|---|
| MMMU val（同分布） | 43.75% | 50.00% | +6.25pp |
| MMLU | 59.97% | 62.97% | +3.00pp |
| ScienceQA | 74.07% | 75.80% | +1.73pp |
| ChartQA | 90.33% | 91.93% | +1.60pp |

E1 的 LoRA 覆盖 36 层语言主干（`q/k/v/o` + `gate/up/down`）与 32 层视觉 MLP
（`gate/up/down`，视觉注意力冻结），共 3,715 万可训练参数（0.98%）。

训练曲线在第 1→2 epoch 交界（1190 步）陡降：loss 1.20 → 0.84，训练 acc 0.38 → 0.65。
acc 的跳幅大于 loss，是因为 argmax 是硬阈值而 CE 是软指标；该台阶源于样本重复曝光，
**不作为泛化证据**——泛化以 MMMU val 的配对提升为准。判读与验证方案见
[`docs/stage2-jev-baseline.md`](docs/stage2-jev-baseline.md)。

复现协议、口径验证与差距归因见 [`docs/repro-mmmu.md`](docs/repro-mmmu.md)。

## 仓库结构

```
jev/         共享包：paths / prompts / data / tracking / stats / models
  evalkit/   可配置评测流水线（dataset / prompt / model / reading / scoring 五步适配）
  patches.py Qwen3-VL 视觉 patch_embed 的等价矩阵乘补丁（绕开 bf16 Conv3d 慢路径）
train/       train.py（配置驱动，支持续跑与 DDP）
eval/        run_eval.py（统一入口）、gen_mmmu_*.py（对接官方脚本）、launch_generate.sh（多卡）
configs/     每个 run 一个 yaml；configs/eval/ 为评测配置
tests/       pytest，题面与数据工具的一致性校验
docs/        见下方
```

数据、模型权重、评测结果都在 `/ssd/yanjc`，由 `jev/paths.py` 统一索引，不入库。

## 快速开始

```bash
PY=/ssd/yanjc/anaconda3/envs/awlt/bin/python

$PY -m pytest -q tests                              # 单元测试
$PY eval/run_eval.py --list                         # 列出各步骤可用的适配器
$PY eval/run_eval.py -c configs/eval/b2_logits.yaml --show-prompt 0   # 查看题面构成

# 训练（阶段 2）
CUDA_VISIBLE_DEVICES=7 $PY train/train.py --config configs/e1-q25vl3b-sft-s0.yaml
torchrun --nproc_per_node=8 train/train.py --config configs/e1-q25vl3b-sft-s0.yaml

# MMMU 官方口径生成 + 打分
CUDA_VISIBLE_DEVICES=2 $PY eval/gen_mmmu_vllm.py --model Qwen3-VL-2B-Instruct \
  --max-tokens 16384 --temperature 0.7 --top-p 0.8 --top-k 20 \
  --repetition-penalty 1.0 --presence-penalty 1.5 --out <输出目录>
cd /home/yanjc/MMMU/mmmu && python main_parse_and_eval.py --path <输出目录> --subject ALL
```

## 文档

| 文档 | 作用 |
|---|---|
| [`docs/progress.md`](docs/progress.md) | **进度**：已完成 / 进行中 / 下一步 / 待讨论议题（定期更新） |
| [`docs/repro-mmmu.md`](docs/repro-mmmu.md) | **MMMU 官方口径复现**：协议、口径验证、差距归因 |
| [`docs/stage1-baseline.md`](docs/stage1-baseline.md) | 阶段 1：评测基线（B1–B6）结果表 |
| [`docs/stage2-jev-baseline.md`](docs/stage2-jev-baseline.md) | 阶段 2：JEV 式 LoRA SFT 的定义与结果 |
| [`docs/stage3-pplt-awlt.md`](docs/stage3-pplt-awlt.md) | 阶段 3：(K, R) 对照协议 |
| [`docs/decisions.md`](docs/decisions.md) | ADR：设计选择与后果 |
| [`docs/README.md`](docs/README.md) | 完整文档地图（含历史规划与提案） |

历史规划、提案原文与过期文档保留在 [`docs/archive/`](docs/archive/) 与 `docs/*-proposal.html`，
不影响当前主线，不必从 README 进入。

## 工作约定

- MMMU validation 只用于评测，**不得**用于选 checkpoint 或调参；训练集不得含 validation 题。
- 训练与评测共用同一套图像预处理口径（`max_pixels` 一致）。
- 关键结论报均值±标准差（≥3 种子），单点差异 < 3pp 不下结论。
- 训练/评测的题面只能来自 `jev/prompts.py`，路径只能来自 `jev/paths.py`。

细节见 [`AGENTS.md`](AGENTS.md)（工作协议）与 [`CLAUDE.md`](CLAUDE.md)（环境与 /ssd 清单）。
