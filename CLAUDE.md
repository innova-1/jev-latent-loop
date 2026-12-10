# CLAUDE.md · jev-latent-loop

判别式多模态决策模型（答案位置读字母 logits）上的算力分配研究：宽度（PPLT 的 K 个 prefill slot）vs 深度（AWLT 的隐层回灌 + 视觉门控）。
评测集 = MMMU validation（816 条 MCQ）。路线三步：**①评测基线 → ②经典 JEV 式 LoRA SFT（新基线）→ ③PPLT / AWLT 超越**，前一步达标才进下一步。

## 必读顺序
1. [`AGENTS.md`](AGENTS.md) —— 工作协议（优先级最高）；§6 是**唯一**状态表。
2. [`docs/README.md`](docs/README.md) —— 文档地图与各文档状态。
3. 当前阶段文档：`docs/stage1-baseline.md` / `stage2-jev-baseline.md` / `stage3-pplt-awlt.md`。
4. 执行计划全文：`~/.claude/plans/mmmu-jev-unified-wigderson.md`。

## 红线（摘自 AGENTS.md，违反即停）
- 改动/新建数据、选训练 split、加数据集：**先问用户**。
- MMMU validation 只用于评测，**不得选 checkpoint、调参**；训练集不得含 validation 题。
- 只 kill 自己启动的进程（按完整 cmdline 精确匹配），绝不 `pkill -f`。
- 只写 `/ssd/yanjc`（本仓库代码除外）；写数据必须 staging → 备份 → 原子替换。
- 长任务 `setsid nohup`，日志写 `/ssd/yanjc/log/awlt/`，汇报后不要原地轮询。
- 汇报三段式：主线进度 / 后台任务 / 需人决策的一件事。

## 代码布局（新体系；旧 `scripts/` 已冻结，只用于数据构建/下载/环境）
```
jev/        共享包：paths  prompts  data  tracking(wandb+registry)  stats  models/{loader,pplt,awlt}
train/      train.py（--config）  launch.sh
eval/       eval_logits.py  eval_generate.py  profile_latency.py  summarize.py
playground/ 探索脚本（单题检查、slot 探针、α 可视化、交互），不写评测集结果
configs/    每个 run 一个 yaml          tests/   pytest          tools/  update_inventory.sh
```
新代码里**题面只能来自 `jev/prompts.py`，路径只能来自 `jev/paths.py`**；不要再拼 `/ssd/yanjc/...`。

## 命令速查
```bash
PY=/ssd/yanjc/anaconda3/envs/awlt/bin/python
$PY -m pytest -q tests                      # 单元测试（prompt 与旧脚本逐字一致、统计、数据工具）
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv   # 开跑前先找空卡（0/1 常被别人占）
bash tools/update_inventory.sh              # 刷新下方 /ssd 清单
```
wandb：project `jev-latent-loop`，group=阶段，name=run_id；日志在 `/ssd/yanjc/log/awlt/wandb`；在线失败自动 offline，之后 `wandb sync`。
run_id 命名：`{阶段}-{底座}-{变体}-s{种子}`（如 `e1-q25vl3b-sft-s0`）。结果登记：`/ssd/yanjc/results/awlt/registry.jsonl`；run card：`docs/runs/`。

## 环境事实
- 8×RTX 4090 24GB，无 NVLink，DDP + LoRA；`/home` 近满，缓存全部指向 `/ssd`；代理 `http://10.0.0.204:1080`。
- 实际环境版本见下方清单（**AGENTS.md §5 写的 torch 2.6.0 / transformers 4.51.3 已过期**）。
- 本仓库不是 git 仓库；代码版本靠 `jev.tracking.code_fingerprint()` 记入 registry。

## /ssd/yanjc 现状
<!-- SSD-INVENTORY:BEGIN -->
_生成于 2026-11-24 15:14，由 `tools/update_inventory.sh` 生成，勿手改本段。_

| 路径 | 内容 | 大小 / 备注 |
|---|---|---|
| `Data/awlt/raw` | 官方 parquet（MMMU、MMLU、ScienceQA、ChartQA、AI2D、TextVQA、DocVQA） | 7.3G |
| `Data/awlt/images` | 解出的 PNG：ai2d, chartqa, chartqa_full, mmmu_official, scienceqa | 4.0G |
| `Data/awlt/jsonl/eval_mmmu.jsonl` | **主评测集**，MMMU validation MCQ，绝不进训练 | 816 条 |
| `Data/awlt/jsonl/train_mmmu_test.jsonl` | 阶段 2 默认训练集，MMMU test MCQ | 9,511 条 |
| `Data/awlt/jsonl/train.jsonl` | mmlu / scienceqa / chartqa_full 混合训练集（**未经确认不得用于 E1**） | 142,706 条 |
| `Data/awlt/jsonl/eval.jsonl` | 旧混合评测集，仅冒烟 | 30,593 条 |
| `Data/awlt/jsonl/*.bak-*`、`jsonl_backup_*` | 历史备份，**不动** | 13 个 bak；jsonl 目录共 1.7G |
| `models/`（软链） | OpenGVLab-InternVL2_5-1B、Qwen2.5-VL-3B-Instruct、Qwen3.5-9B、Qwen3.8-27B、gemma-3-4b-it | 指向 `/ssd/common/LLMs/` |
| `models/Qwen3-VL-2B-Instruct/` | 本地目录 | 4.0G |
| `models/_smoke_ddp/` | 本地目录 | 82M 冒烟遗留 |
| `models/_smoke_e1/` | 本地目录 | 82M 冒烟遗留 |
| `models/_smoke_e1b/` | 本地目录 | 82M 冒烟遗留 |
| `models/_smoke_e1c/` | 本地目录 | 82M 冒烟遗留 |
| `models/_smoke_e1d/` | 本地目录 | **空目录** 冒烟遗留 |
| `models/ckpt_e1_lora/` | 本地目录 | **空目录** |
| `results/awlt/` | 评测结果 jsonl 22 个；`registry.jsonl` 尚未创建 | 1.5M |
| `log/awlt/` | 日志 73 份；`wandb/` 尚未创建 | 508K |
| `tmp/` | vllm_cache, vllm_cache_a, vllm_cache_g2, vllm_cache_l | 696M |
| `anaconda3/envs/awlt` | `/ssd/yanjc/anaconda3/envs/awlt/bin/python`；torch 2.9.0，transformers 4.57.6，vllm 0.11.2，peft 0.22.0，wandb 0.31.2，pytest 9.2.0 | 解释器 3.11.18 |
| `hf_cache`、`pip_cache`、`pip_tmp`、`Software`、`project/awlt`、`envs` | 缓存与预留目录 | 基本为空 |
<!-- SSD-INVENTORY:END -->

刷新规则：每个阶段结束、或新增大文件后运行 `bash tools/update_inventory.sh`。该脚本只读 `/ssd/yanjc`，只改上面标记块内的内容。
