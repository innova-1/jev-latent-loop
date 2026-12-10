# 资源盘点与研究计划（基线 → JEV 式基线 → PPLT/AWLT 扩展）

> 版本 v1 · 2026-11-24 · 状态：**草案，待用户确认**（§7 列出 5 个待确认项）
>
> 本文档做三件事：①盘点现有文件与资源；②定义基线测试与基线实现；③把 PPLT / AWLT 两份提案落成可执行的分阶段计划。
> 与 `AGENTS.md` 的关系：主线仍是 E0→E4；本文只细化，不改主线。冲突时以 `AGENTS.md` 为准。
> 事实标注：「已核实」= 本次直接读到文件/日志；「未核实」= 来自文档或推测。

---

## 1. 现有资源盘点

### 1.1 文档（`~/jev-latent-loop/docs/`）

| 文件 | 内容 | 现状 |
|---|---|---|
| `AGENTS.md` / `README.md` | 工作协议 / 项目总览 | AGENTS §6 状态表**已过期**（仍写 E0 待修、E1 未开始），README 的清单仍停在 W1 |
| `experiment-roadmap.md` | E0–E4 路线，底座写的是 Qwen2.5-VL-3B | 底座与现实不符（E0 实际用 Qwen3-VL-2B） |
| `e1-e3-plan.md` | 以 Qwen3-VL-2B 为底座的 E1/E3 方案，4 个待确认项 | 最新，但 E1 耗时预估（3–4 h）与实测不符 |
| `decisions.md` | ADR-001~034 | 有效；ADR-002/003/015/025 是实现细节来源 |
| `lit-review.md` / `portfolio.md` | 先行工作（CVRR、PCCoT、ParaThinker、filler tokens）与 (K,R) 设计空间 | 有效，决定了"算力分配律"叙事 |
| `tech-plan.md` / `experiment-plan.md` / `prereg.md` | AWLT 深度臂设计、H1–H7、预注册阈值 | 针对 7B；阈值需按 2B/3B 重新校准 |
| `pplt-proposal.html` / `awlt-proposal.html` | 两份原始提案 | 背景；其中若干数字（0.3 s、3.4× 等）已被 ADR-014/021/024 修正 |

### 1.2 代码（`scripts/`，均已核实存在）

| 脚本 | 用途 | 可复用性 |
|---|---|---|
| `eval_vllm.py` | vLLM 批量生成式评测，官方 MMMU 超参 | **E0 与所有后续评测的主口径** |
| `eval_baseline.py` | logits / next-token 两种读法 | 决策式读法的参考实现（`fig_letter`） |
| `eval_generate.py` | HF 生成式评测 | 备用 |
| `smoke_test.py` | 字母 token、显存、P/D/C 耗时体检 | 直接复用于延迟测量 |
| `train_lora.py` | `--mode sft|pplt` 统一入口，DDP + LoRA，答案位置 CE | E1 已有；pplt 分支存在但**未验证** |
| `prepare_mmmu_train.py` | 由 MMMU test 生成训练 jsonl | 已跑完 |
| `build_mcq.py` / `build_images.py` / `build_extra.py` | 多数据集统一成 MCQ jsonl | 已跑完（产物见下） |
| `fetch_data.sh` / `setup_server.sh` / `check_env.sh` / `run_c_pipeline.sh` | 环境与数据流水线 | 稳定，不动 |

缺失：`model_awlt.py`、`eval_logits.py`（e1-e3-plan 已列但未写）、AWLT 的训练分支。

### 1.3 数据（`/ssd/yanjc/Data/awlt/jsonl/`，已核实行数）

| 文件 | 条数 | 备注 |
|---|---|---|
| `eval_mmmu.jsonl` | 816 | **主评测集**，MMMU validation MCQ，不得进训练 |
| `train_mmmu_test.jsonl` | 9,511 | E1 当前训练集，全部带图；答案分布 A2627/B2567/C2343/D1762/E189 及少量 F–I |
| `train.jsonl` | 142,706 | mmlu / scienceqa / chartqa_full，**用户此前未批准用于 E1，除非明确确认** |
| `eval.jsonl` | 30,593 | 旧混合评测集，仅作冒烟（59.5% logits，Qwen2.5-VL-3B） |
| `*.bak-*`、`jsonl_backup_*` | — | 历史备份，不动 |

### 1.4 模型（`/ssd/yanjc/models/`，已核实）

| 模型 | 参数 | 状态 | 备注 |
|---|---|---|---|
| Qwen3-VL-2B-Instruct | 2B | 本地完整，**E0 已用** | DeepStack 多层视觉注入；HF 前向实测 3.8–4.2 s（带图，原因未核实） |
| Qwen2.5-VL-3B-Instruct | 3B | 软链，完整 | 带图前向 226 ms（实测）；结构简单，AWLT 视觉支路好接 |
| gemma-3-4b-it | 4B | 软链 | 跨家族确认用 |
| InternVL2.5-1B | 1B | 软链 | 冒烟 / 规模下限 |
| Qwen3.5-9B / Qwen3.8-27B | 9B/27B | 软链 | 仅 4-bit 推理，做"扩容"对照点 |

### 1.5 环境与算力

- Python：`/ssd/yanjc/anaconda3/envs/awlt`（torch 2.6.0+cu124，transformers 4.51.3，已装 vLLM 与 wandb）。
- GPU：8×4090，当前 0/1 号卡被他人占用，2–7 空闲（共享，用前必须 `nvidia-smi`）。
- 代理出口唯一（10.0.0.204:1080）。

### 1.6 已有结果与已知问题

**E0（Qwen3-VL-2B，MMMU val 816，vLLM 生成式）**：采样 50.00%，贪心 49.14%；未截断 535 条 58.5%，截断 281 条 31.3%。

**E1 现状**：两次启动均在数十步后被 SIGTERM，无 checkpoint。实测约 100 s/步（4 卡 DDP，298 步），预计 ~8 h，是原预估的 2 倍以上。

已识别的问题（按对计划影响排序）：

1. **E1 判据可能被"格式"污染。** E0 的 31.3% 截断子集说明大量损失来自生成过长而非能力不足。E1 训练答案位置 CE，会教模型直接短答，必然"修复"截断。因此 E1 ≥ 55% **不能**证明 LoRA 学到了知识。必须有控制：同一模型、同一读法（logits）、不训练的 E0-logits，以及用生成式评测但 prompt 强制短答的 E0-short。
2. **训练/评测口径不一致。** 训练 = 答案位置 CE（决策式），E0 = 生成式。两者数字不能直接相减，E1 必须同时报 logits 与生成式。
3. **MMMU test 标签来源需核实。** 官方 MMMU test split 的答案是不公开的；本地 parquet 里却有字母答案（还见到 `24` 这样的非字母值）。**未核实**这些标签从何而来、是否可靠。若标签是占位或有噪声，E1 训练集不可用。这是 E1 重启前必须先查的一件事。
4. **E1 与 E0 的 prompt 是否一致**未核实（E0 用 Figure 10 格式）。
5. **Qwen3-VL 慢的原因未知**，可能是 HF 实现/attention 路径/图像分辨率，需 profile。
6. 两次 SIGTERM 的发送方未知。

---

## 2. 研究问题与成功标准

沿用 ADR-026：不再声称新机制，问的是**判别式多模态决策模型里，额外算力放在宽度（PPLT 的 K 个 prefill slot）还是深度（AWLT 的 R 步隐层回灌）更划算，以及视觉回看门控是否有独立贡献。**

分层成功标准（先写死，结果出来后不改）：

| 阶段 | 通过 | 不通过时 |
|---|---|---|
| B（基线） | 各读法数字稳定可复现，且得到"格式修复"与"能力提升"的拆分 | 先修评测，不进 E1 |
| E1 | logits 读法 ≥ E0-logits + 3pp，**且** 生成式同向 | 查标签/格式，不进 E2/E3 |
| E2 | 存在 K 使 > E1 且 K0≡E1（逐位 <1e-4） | 记负结果，继续 E3 |
| E3 | 存在 n 使 ≥ E1 + 2pp；α_v 贡献 ≥ 1pp | 删门控，保留纯回灌 |
| E4 | 同算力 (K,R) 面上给出可复现结论（含"全平"） | 按 ADR-026 写成负结果 |

注：2B 模型在 816 条上的 95% 置信区间约 ±3.4pp，**小于 3pp 的差异不下结论**，需多种子或更大评测集（见 §3.3）。

---

## 3. 阶段 B · 基线测试

### 3.1 要测的读法（同一模型、同一 816 条）

| 编号 | 读法 | 作用 |
|---|---|---|
| B1 | 生成式，官方超参（已有 50.00%/49.14%） | 与公开口径对齐 |
| B2 | **logits，答案位置，Figure 10 prompt** | 决策式零点，E1/E2/E3 的直接对照 |
| B3 | 生成式 + 强制短答（`max_tokens`≈8，或前缀 "Answer:"） | 剥离"截断"因素，量化格式贡献 |
| B4 | B2 随机排列选项 ×3 | 估计位置偏置与噪声下限 |
| B5 | 灰图 / 无图 | 视觉必要性（ADR-018），为后续"视觉门控"分层备用 |

关键对读：**B3 − B1 = 纯格式收益**；**E1 − B2 = LoRA 真实收益**。没有 B2/B3，E1 的任何提升都无法归因。

### 3.2 延迟测量（ADR-014，只报相对倍率与吞吐）

分段：视觉编码 V、prefill P、单步 decode D、其他 O。用 `smoke_test.py` 扩展，batch=1 与 batch=8/32 各测。同时回答"Qwen3-VL HF 前向为何 4 s"——对比 sdpa/eager/flash、固定 `max_pixels`、是否含首次编译。

### 3.3 评测集

主集 816 条不变。为能分辨 ≤2pp 差异：所有关键结论用 **3 个随机种子**（训练种子）报均值±标准差；必要时按 MMMU 的 30 个学科/难度分层汇报。是否另建更大评测集属"新建数据"，**需用户确认**（见 §7）。

### 3.4 产出

`results/awlt/B*.jsonl` + 一张汇总表（`docs/baseline-results.md`）。

---

## 4. 阶段 C · 选择模型并实现 JEV 式基线

### 4.1 "JEV 式"的操作性定义

综合 proposal 与 ADR-003/004：**单次前向、封闭候选、答案位置读 `ĠA…ĠX` 的 lm_head logits、CE 只在该位置**，不生成、不解码控制 token，延迟≈一次 prefill。我们的 E1 就是这个定义的最小实现（已写在 `train_lora.py --mode sft`）。注意：这是对 JEV/JEMM **思路**的自实现，**不是官方 JEV 数字**（ADR-012）。

### 4.2 模型选择

| 方案 | 优点 | 缺点 |
|---|---|---|
| **Qwen3-VL-2B**（E0 已用） | 基线已有；2B 训练省；与 AGENTS 当前口径一致 | DeepStack 改动复杂，AWLT 视觉支路要绕开主干；HF 前向很慢，原因未明；2B 对"宽度/深度"可能太弱，差异被噪声吞掉 |
| **Qwen2.5-VL-3B** | 结构简单（视觉 token 直接进 LLM 输入）；实测前向快 20×；ADR-031 已选为主底座；slot/回灌/末层支路都好接 | 需补跑 B1–B5；MMMU 分数需重测 |
| gemma-3-4b | 跨家族 | 更慢更大，只做确认 |

**建议**：机制研究（E2/E3/E4）用 **Qwen2.5-VL-3B** 做主底座，Qwen3-VL-2B 保留为"E0 参考与跨代确认"。理由：①机制实验要的是可控、可改、快迭代，Qwen2.5-VL 的 LoRA + 输入侧修改最简单；②训练速度差一个量级，直接决定能跑几个种子；③`roadmap` 与 ADR-031 本来就是这个选择，Qwen3-VL-2B 是中途因 E0 需要引入的。**代价**：需要补一套 B1–B5，约半天。这是模型选择，待确认（§7-①）。

若用户坚持 Qwen3-VL-2B，则先完成 §3.2 的 profile；若定位出慢的根因并可修复，也可继续用它。

### 4.3 基线实现步骤

1. **先解决 E1 的三个前置问题**：核实 MMMU test 标签来源与可靠性；确认 E1 prompt 与评测一致；定位 SIGTERM 来源。
2. 确定训练数据（见 §7-②：仅 MMMU test，还是加入 `train.jsonl` 里的 scienceqa/mmlu/chartqa 子集）。任何数据决策须用户确认。
3. 重启 E1：用 `setsid nohup` 后台、`--preload`、固定种子；先 20 步冒烟确认 loss 下降与显存，再全量。
4. 评测：同一 checkpoint 同时跑 logits 与生成式；写 `eval_logits.py`。
5. 恒等性：LoRA 关闭（rank=0 / adapter disable）时与 B2 逐位一致。

产物：`models/ckpt_e1_lora/`（3 个种子）+ E1 结果表。**E1 判据按 §2 执行，而非原 e1-e3-plan 的"≥55%"。**

---

## 5. 阶段 D · 结合 PPLT 与 AWLT 的实现计划

### 5.1 两个提案的对照与取舍

| 维度 | PPLT（宽度） | AWLT（深度 + 视觉门控） |
|---|---|---|
| 机制 | prefill 中放 K 个 `<slot>`，一次前向 | R 步隐层回灌，每步可加门控视觉 cross-attn |
| 新增 token | `<slot>`（1 个，embedding 共享） | 无新 token；γ·LN(h) 回灌，`<think>` 仅作读出位 |
| 训练 | 单阶段，CE 只在答案位置；K 随机采样 {1,2,4,8} | 两阶段（S1 纯回灌 α_v=0 → S2 放开门控） |
| 读出 | 增量注入：h_ans + Σa_i·W·h_slot_i（ADR-025） | 每步 `p_cand`；halt 门控 |
| 成本 | ~1 次前向；批处理友好 | R 次 decode，需定制循环 |

对原提案的修正（均已在 ADR 中，此处汇总，防止被原提案数字带偏）：

- 延迟：不再引用 "0.3 s" 或 "PPLT 比 AWLT 快 3.4×"。真实估计是 AWLT n=4 与 PPLT K=4 相差约 16%（ADR-024），**吞吐**才是 PPLT 的主要卖点，且必须实测。
- PPLT 原始读出（对 slot 做 post-hoc 加权后直接 `lm_head`）在分布上是分布外（slot 从未被监督成答案位）；改为增量注入。
- AWLT 原伪代码里 `h_mix` 当输入 embedding 不成立；改为末层增量门控（ADR-015）。
- 两者的"新机制"已被 CVRR、PCCoT、ParaThinker、filler tokens 覆盖（ADR-026）；贡献定位是**算力分配律**。
- PPLT 提案自审 #1/#2：slot 无监督、selection 可能退化为"只看最后 slot"，所以 K 消融与 "last-slot / uniform" 对照是硬要求。

### 5.2 实施顺序（每步通过才进下一步）

**D1 · E2 PPLT（先做，成本最低）**
- 在 `train_lora.py --mode pplt` 上验证：加 `<slot>`、K 随机采样、`resize_token_embeddings`（`modules_to_save` 带 embed/lm_head 会增加可训参数，需注意显存）。
- 变体：K∈{0,1,2,4,8}；对照：last-slot（Pause tokens）、uniform 平均、`<slot>` 位置打乱。
- 检查：K=0 ≡ E1；slot 可解码性探针（用 slot hidden 单独预测答案，随 K 上升才算承载信息）。

**D2 · E3 AWLT**
- 写 `model_awlt.py`：回灌 γ（初始化 σ_emb/σ_h，ADR-002）、门控视觉支路、α_v=0 恒等性测试。
- 视觉支路按 e1-e3-plan 决定 1：绕开主干、取视觉塔输出做 K/V（Qwen2.5-VL 上也可直接取视觉 token 的某层 K/V，更简单；待实现时选择，需在 Qwen2.5-VL 上做"读对层"的恒等性测试）。
- 变体：n1（≡E1）、n2、n4、n4-noV（α_v≡0）、α≡1（CVRR 式无条件重读，ADR-028 要求）。
- 训练时不 break（ADR-006）；先 S1 再 S2。

**D3 · E4 同算力 (K,R) 面**
- 设计点（ADR-027）：`(0,1) (1,2) (1,4) (2,1) (4,1) (8,1) (2,2) (4,2)`；按"层-位置数"对齐算力。
- 分层变量：候选相似度（margin）、组合深度 t\*、视觉必要性（B5 灰图反事实）、P/D 比。
- 必跑对照：CVRR 式（α≡1）、ParaThinker 式文本并行、PCCoT 式 Jacobi（R>1，K>1）。
- α 置换检验（ADR-019）、确认偏误三检（ADR-017），仅在最优 (K,R) 点做。

**D4 · 规模与稳健性**
- gemma-3-4b 跑 3 个配置（跨家族）；Qwen3.5-9B / 27B 4-bit 仅推理，作为"扩容"对照点。
- 注意：训练臂只有 1–4B，规模结论必须靠推理点承担，limitation 里写清。

### 5.3 主要风险与前置检验

| 风险 | 检验 | 对计划的影响 |
|---|---|---|
| 训练集太小（9.5k）→ 差异被噪声吞掉 | 3 种子 + 置信区间 | 若 ≤2pp 不下结论，需加数据（须用户确认） |
| 提升来自格式而非机制 | B2/B3 控制 | 所有对比都以 E1（同数据同格式）为准，不以 E0 为准 |
| MMMU 题目对"思考"不敏感（多为知识题） | B5 灰图 + 分科分层 | 若整体全平，转 ScienceQA/ChartQA 层做分层结论（须确认） |
| slot 退化 / α_v 不分化 | last-slot 对照、熵与 α 分布监控 | 触发降级路径（见各提案自审） |
| 2B/3B 太弱 | E0/B 阶段的随机基线对比 | 换更大底座只做推理点 |
| 共享 GPU 随时被占 | 先 `nvidia-smi`，checkpoint 频繁保存 | 训练需可续跑（当前脚本未验证） |

---

## 6. 排期（按实际算力估计，约 3–4 周；比原 12 周短，因为取消 7B 与 JevBench 线）

| 周 | 内容 | 产出 |
|---|---|---|
| W0（1–2 天） | 解决 §1.6 的 1/3/4/5/6，更新 AGENTS §6，决定底座与训练集 | 决策记录（新 ADR-035+） |
| W1 | 阶段 B：B1–B5 + 延迟 profile；写 `eval_logits.py` | `baseline-results.md` |
| W1–W2 | 阶段 C：E1 × 3 种子 | E1 表 + 恒等性 |
| W2 | D1：E2 K 扫描 + 对照 | E2 表 + slot 探针 |
| W3 | D2：`model_awlt.py` + E3 n1/n2/n4/noV | E3 表 |
| W3–W4 | D3：(K,R) 同算力对照、置换检验 | 主图（精度-算力） |
| W4 | D4 + 写作 | 报告 |

训练时间估计的前提是 §3.2 解决了速度问题；若不解决，E1 单次 ~8 h × 3 种子 × 多个变体不可行。

---

## 7. 需要用户确认的事项

| # | 事项 | 我的建议 |
|---|---|---|
| ① | 机制研究主底座：Qwen2.5-VL-3B 还是 Qwen3-VL-2B | Qwen2.5-VL-3B 主，Qwen3-VL-2B 作参考 |
| ② | E1 训练集：仅 MMMU test（9,511）还是追加 `train.jsonl` 子集 | 先核实 test 标签；仅 test 跑通后再议追加 |
| ③ | 是否同意把 E1 判据改为"logits 对 B2 的提升 + 生成式同向"，而非"≥55%" | 同意 |
| ④ | 是否同意阶段 B 补跑 B2–B5（不训练、不改数据，只是评测） | 同意 |
| ⑤ | 是否允许更新 `AGENTS.md` §6 状态表与 README 清单 | 同意（纯文档） |

在你确认前，我不动数据、不启动训练；①–⑤ 之外的"先核实 MMMU test 标签来源"与"定位 Qwen3-VL 慢的原因"是只读检查，可立即做。
