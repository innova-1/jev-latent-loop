# AGENTS.md · 本项目的工作协议

> 这份文件是本仓库的**常驻指令**。每次开工先读它。它优先于临时的调试冲动。

---

## 1. 主线只有一个

**E0 → E1 → E2 → E3 → E4 决策**（见 [`docs/experiment-roadmap.md`](docs/experiment-roadmap.md)）：

```
E0  原生模型基线（不训练）：logits 与 next-token 两种读法，出准确率 + 时延
E1  LoRA SFT 基线
E2  PPLT 范式（prefill 并行 K 个 slot）
E3  AWLT 范式（隐层回灌 + 视觉门控）
E4  同算力对照 → 决定走哪条线
```

**评测集：MMMU validation（官方 `MMMU/MMMU`，816 条 MCQ）**，文件 `Data/awlt/jsonl/eval_mmmu.jsonl`。

> 任何不在上面五步里的工作，都是支线。支线只有在"主线被它阻塞"时才做，且做完立刻回主线。

## 2. 卡住时的正确姿势

| 情形 | 做法 |
|---|---|
| 需要长时间跑（下载/转换/训练/评测） | 用 `setsid nohup ... &` 挂后台，写日志到 `$AWT_ROOT/log/awlt/`，**立刻回到对话汇报**，不要守在那里轮询 |
| 数据管道报错 | 记下错误，挂后台重试（带退避），同时继续推进主线里不依赖它的部分 |
| 环境/配额/权限问题 | 一次尝试 + 一次确认，仍不行就汇报，要求人决策；不要反复试同类命令 |
| 发现新想法 | 记进 `docs/` 或 ADR，**不改变当前主线**，等 E4 决策后再说 |
| **任何要动手构建/改动数据的决定** | **先问用户，得到确认再执行**。包括：用哪个 split 训练、加不加数据集、改不改格式 |
| **清理进程** | **只 kill 自己启动的进程**（按完整 cmdline 精确匹配）。绝不 `pkill -f` 模糊匹配，不碰别人的进程 |

**禁止**：为了让某一步"更好"而重写已经能跑通的东西；在没有跑通 E0 的情况下讨论机制设计；
**未经确认就自建数据集或改数据流程**（已经发生过一次，用户明确禁止）。

## 3. 汇报格式

每次对话汇报包含三件事：
1. **主线进度**：现在在 E?，这一步的判据是多少，当前数字是多少
2. **后台在跑什么**：任务、日志路径、预计结束时间
3. **需要人决策的一件事**（如果没有，就说没有）

## 4. 硬约束（不得违反）

- **不改官方数据内容**：题面、选项、答案一律原样。只允许加格式（编号、图像路径）。去重必须区分大小写。
- **不污染评测集**：任何进训练的数据都不得出现在 MMMU validation 里。lmms-lab 版 MMMU 已禁用。
- **写文件必须可回滚**：staging → 备份 → 原子替换；任何数据集转换失败就整体不提交。
- **不往 `/ssd/yanjc` 以外写**；不删除自己没有明确要求删的数据。

## 5. 环境速查

```
AWT_ROOT=/ssd/yanjc
env:      /ssd/yanjc/anaconda3/envs/awlt/bin/python   (torch 2.9.0+cu128, transformers 4.57.6, vllm 0.11.2；最新版本见 CLAUDE.md 清单)
models:   /ssd/yanjc/models/{Qwen2.5-VL-3B-Instruct, gemma-3-4b-it, ...}
data:     /ssd/yanjc/Data/awlt/{raw,images,jsonl}
日志:     /ssd/yanjc/log/awlt/
结果:     /ssd/yanjc/results/awlt/
代理:     http://10.0.0.204:1080（出口唯一，实测 13 MB/s）
GPU:      8×4090，常被别人占用，先 `nvidia-smi` 找空卡
```

## 6. 当前状态（每次更新）

| 项 | 状态 |
|---|---|
| 数据 | train 142,706（mmlu/scienceqa/chartqa_full）；**eval_mmmu.jsonl 816 条已就绪**；`train_mmmu_test.jsonl` 9,511 条（MMMU 官方已公布 test 答案，标签可用） |
| 路线（2026-11-24 确认） | ①评测基线 → ②经典 JEV 式 LoRA SFT（新基线）→ ③PPLT/AWLT 超越；前一步达标才进下一步。执行计划见 `~/.claude/plans/mmmu-jev-unified-wigderson.md`，文档地图见 `docs/README.md` |
| 新脚本体系 | `jev/ train/ eval/ playground/ configs/ tests/ tools/` 已建骨架：`jev/{paths,prompts,data,tracking,stats}` 与 17 项单元测试已就绪；**旧 `scripts/` 冻结**；`eval/`、`train/`、`models/` 待实现 |
| 阶段 1 | Qwen2.5-VL-3B 的 B1–B6 在 `registry.jsonl` 已有记录（2026-11-24；logits 43.75%、强制短答 44.49%、灰图 37.87%、选项置换 43.9–47.9%）；`stage1-baseline.md` 结果表已于 2026-12-01 回填；延迟剖析 L、Qwen3-VL-2B 复核、重复运行判据（≤0.5pp）均未做；`b2o` 因参数错误无结果 |
| 数据审计 A1–A3（2026-12-01，只读）与修复 | **`chartqa_full` 的 `image` 字段已修复（用户 2026-12-01 批准）**：train 30,161 + eval 2,491 行补上 `images/chartqa_full/{split}-{j}.png`，并重解了 1 张零字节图 `train-0.png`；备份 `*.bak-20261201-234737`，脚本 `tools/fix_chartqa_full_image.py`，日志 `log/awlt/fix_chartqa_full_apply.log`。MMMU val/ScienceQA 真泄漏 <1%（约 3 / 69 条）→ 已生成排除表 `configs/exclusions.json`（`tools/build_exclusions.py`；训练排除 MMMU test 4 条、评测排除 ScienceQA 69 条，**训练/评测脚本尚未接入**）；MMLU 划分无泄漏；详见 `docs/paper-plan.md` §3.1b |
| 论文与毕设计划（2026-12-01 起草，**Proposed**） | [`docs/paper-plan.md`](docs/paper-plan.md)：(K,R) 算力分配研究；评测需扩到多来源（待 §9 D-1 确认）；排期 W1 = 12/01，实验冻结 03/22，投稿目标 5 月中旬 |
| E0（旧口径） | Qwen3-VL-2B 生成式 50.00%/49.14%，见下；尚未用新脚本复核 |
| E1（旧脚本） | 启动两次均被 SIGTERM，无 checkpoint，~100 s/步；**作废，待新脚本重做** |
| E2–E4 | 未开始 |

**E0 已完成**（Qwen3-VL-2B-Instruct + MMMU validation 816 条，vLLM 生成式官方超参）：
- 采样 **50.00%**，贪心 **49.14%**
- 未截断子集（535 条）**58.5%** = 模型真实水平；截断子集（281 条）31.3%
- 结论：单纯调 prompt / 贪心无效，截断是主要损失；50% 作为基线接受

**下一步**：实现 `jev/models/loader.py` 与 `eval/`，跑阶段 1（B1–B6，主底座与参考底座各一遍）。
**待用户确认**（ADR-035~040 为 Proposed）：主底座（建议 Qwen2.5-VL-3B）、"基线水平"是否对齐官方分数、是否 `git init`、E1 是否追加 `train.jsonl` 子集。旧方案 [`docs/e1-e3-plan.md`](docs/e1-e3-plan.md) 已被 stage2/stage3 文档取代。
