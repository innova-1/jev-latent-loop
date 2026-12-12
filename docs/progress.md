# 进度

> **用途**：只记"做完了什么、正在做什么、接下来做什么"。
> 设计方案见 `stage*/`、结论细节见 `repro-mmmu.md`、决策理由见 `decisions.md`，这里不重复。
> **更新规则**：每完成一个实验或做出一个决定，追加一行；每周至少核对一次状态。

## 当前状态

阶段 ①（评测基线）已完成：Qwen3-VL-2B 在 MMMU 官方口径下 **50.67%（900 题）**，官方 54，差 3.33pp。
阶段 ②（JEV 式基线 E1）在旧底座 Qwen2.5-VL-3B 上有单种子结果，**换底座后需重做**，尚未开始。
阶段 ③（K/R 探索）未开始。

## 已完成

| # | 事项 | 结果 | 证据 |
|---|---|---|---|
| 1 | 重建评测管线（`jev/evalkit/`，五步适配 + 统一入口） | 52 项测试通过 | `tests/` |
| 2 | 对接 MMMU 官方脚本（生成 → 官方 `main_parse_and_eval.py` 打分） | 产物格式被官方脚本直接接受 | `eval/gen_mmmu_official.py` |
| 3 | 补齐评测集：下载 Sociology validation（30 条） | 900 题完整（847 多选 + 53 开放） | `Data/awlt/raw/mmmu_official/Sociology/` |
| 4 | 验证官方计分口径 | 官方 Overall 含开放题，分母 900（用官方自带 LLaVA 示例输出复现 36.7%） | `repro-mmmu.md` §5 |
| 5 | 底座复现：Qwen3-VL-2B | 50.67% vs 官方 54，差 3.33pp | `repro-mmmu.md` §3 |
| 6 | 底座复现：Qwen2.5-VL-3B | 41.11% vs 官方 53.1，差 12pp；题面/分辨率/图像预处理/解析/解码/CoT/few-shot 均已排除 | `stage1-baseline.md` |
| 7 | 长输出复读问题定位与解决 | 撞上限 34.5% → 23.0%；`presence_penalty=1.5` 是主因，单加长度无效 | `repro-mmmu.md` §4 |
| 8 | E1（JEV 式 LoRA SFT）在 Qwen2.5-VL-3B 上 | 单种子 s2：MMMU val 43.75 → 50.00（+6.25pp）；MMLU +3.00 / ScienceQA +1.73 / ChartQA +1.60 | `stage2-jev-baseline.md` |
| 9 | E1 的 LoRA 覆盖范围核对 | 348 模块（语言 36 层×7 + 视觉 32 层×MLP），3,715 万参数（0.98%） | `stage2-jev-baseline.md` |
| 10 | 训练曲线分析 | 陡降在第 1190 步（第 2 epoch 边界），属重复曝光效应；acc 跳幅大是 argmax 阈值效应 | `stage2-jev-baseline.md` |
| 11 | Qwen3-VL 视觉塔 bf16 慢路径修复 | patch_embed 改写为矩阵乘，约 6800× | `jev/patches.py` |
| 12 | 多卡生成与截断重跑工具 | 按学科/按题分片，自动合并 | `eval/launch_generate.sh`、`eval/rerun_truncated.py` |
| 13 | 仓库入库与文档整理 | GitHub `innova-1/jev-latent-loop`，README 重写 | 本仓库 |

## 进行中

- 无。当前所有后台任务已结束。

## 下一步（短期，按优先级）

| # | 事项 | 为什么现在做 | 预估 |
|---|---|---|---|
| 1 | **E1 在 Qwen3-VL-2B 上重做（1 种子）** | 换底座后旧的 +6.25pp 不能沿用；且必须先验证微调后 logits 读法可用（零样本时字母概率质量只有 0.21） | 训练 2–3 h + 评测 |
| 2 | 中间 checkpoint 验证训练台阶 | 判断陡降是"学会"还是"记住"，决定 2 epoch 是否必要 | 2.4 h + 3 次评测 |
| 3 | 补齐 3 种子，过 H0 判据 | 单种子不足以支撑任何结论 | 视 1 的结果 |
| 4 | 固定评测口径 | 目前 900 Overall 与 847 多选两套数并存，容易误用 | 半天 |

## 长期

- 阶段 ③：(K, R) 网格的对照实验（等阶段 ② 过判据后再定规模）。
- 毕设写作与论文投递。

## 待讨论（三个议题）

### 1. JEV 决策模型的实现路线：微调 vs 提示词

需要文献调研后才能定。待查的问题：

- JEV 原始工作具体怎么读出答案、损失怎么定义；
- 判别式读法（答案位置字母 logits）与生成式的对比结论，在多模态场景是否成立；
- 选项顺序偏置（本项目实测 base 有强烈 B 偏置）在文献里的处理方式；
- 提示词路线（零样本 / CoT / few-shot）在本任务上的上限。

已知实测证据：本任务上 5-shot 反而更差（B 偏置从 79% 推到 93%）；
CoT 比直接回答低 7.9pp；预填 `Answer:` 掉 15pp。这三条支持"提示词路线收益有限"。

### 2. 底座选择：Qwen3-VL-2B vs Qwen3.5-9B / Qwen3.8-27B

已核实的事实：

| 底座 | 视觉 | 文本层 | 备注 |
|---|---|---|---|
| Qwen3-VL-2B-Instruct | 有（24 层） | 28 | 已复现官方分数（差 3.33pp） |
| Qwen3.5-9B | 有（27 层） | 32 | **transformers 4.57.6 不支持** `Qwen3_5ForConditionalGeneration`（ImportError） |
| Qwen3.8-27B | 有（27 层） | 64 | 同上；bf16 约 54 GB，单卡放不下 |

待定：是否值得为更大底座升级 transformers（可能影响 vLLM 与现有 Qwen3-VL 流程的兼容）。

### 3. 评测读法作为主指标

生成式（官方口径）与答案位置 logits（与 E1 训练目标一致）两套读法各有用处，
但目前的数字混在一起。需要定：主线报哪个、另一个是否只作 sanity check。
