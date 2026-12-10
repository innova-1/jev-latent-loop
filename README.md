# AWLT · Attention-Weighted Latent Thinking

判别式多模态决策模型：每一步 latent thinking 里，由模型自己决定"继续想"与"回看图"的权重（α），同一个权重在推理时用 **κ + budget** 调思考强度。

> 一句话：`h ← h + α_v · W_o · CrossAttn(W_q·LN(h), K_img, V_img)`，其中 α_v 是学出来的、逐样本逐步的一维门。α_v=0 就退回纯 latent 循环，α_v=1 就退回"每步重看图"。

- 底座：`Qwen2.5-VL-7B-Instruct-modelscope`（主，bf16 LoRA）+ `Qwen3.5-9B`（同族校验，QLoRA）
- 硬件：8×RTX 4090 24 GB 单节点（无 NVLink）→ DDP + LoRA，禁 TP/FSDP
- 规模：~135 节点·h，12 周（算力利用率 ~8%，瓶颈在数据与判读）

## 当前方向：宽度 vs 深度（2026-11-23 决策）

三份提案（AWLT / PPLT / TATT）已评估。**PPLT 与 AWLT 合并为一篇等算力对照**：同算力下，prefill 并行的"宽度"能否替代隐层递推的"深度"。TATT 拆为独立项目，且其 core insight 需重写（outcome ≠ label）。

见 [`docs/portfolio.md`](docs/portfolio.md)。**2026-11-23 文献复查后主线再修订**：两个机制都已被抢先（CVRR / PCCoT / ParaThinker / filler tokens），改为"判别式决策的算力分配律"，设计空间扩为 (K, R) 二维。见 [`docs/lit-review.md`](docs/lit-review.md) 与 portfolio §8。tech-plan / experiment-plan 描述的是深度臂（AWLT），作为 (1,R) 列继续有效。

## 文档地图

| 文档 | 作用 | 读者 |
|---|---|---|
| [`docs/cluster.md`](docs/cluster.md) | **集群环境**：机器/端口、存储配额、代理与 1 Mbps 带宽、常见坑 | 要开跑的人 |
| [`docs/impl-plan.md`](docs/impl-plan.md) | **实施规划**：真实模型/数据对照、存储约束、8 配置实参、12 周排期 | 要开跑的人 |
| [`docs/lit-review.md`](docs/lit-review.md) | **文献复查**：四篇先行工作、可行性重估、换问题 | 决策者 |
| [`docs/portfolio.md`](docs/portfolio.md) | **取舍与合并**：三提案对比、(K,R) 网格、修订排期 | 决策者 |
| [`docs/tech-plan.md`](docs/tech-plan.md) | **设计规格（深度臂）**：门控支路、query 源、loss、数据、工程、算力 | 实现者 |
| [`docs/experiment-plan.md`](docs/experiment-plan.md) | **实验计划**：G0 + H1–H7、E0–E11、消融、12 周排程 | 做实验的人 |
| [`docs/prereg.md`](docs/prereg.md) | **预注册**：冻结阈值、停止规则、负结果承诺 | 评审 / 未来的自己 |
| [`docs/decisions.md`](docs/decisions.md) | **ADR-001~021**：每个设计选择的背景与后果 | 想改设计的人 |
| [`docs/env-inventory.md`](docs/env-inventory.md) | **环境与公共模型清单**：8 卡状态、可用底座、LFS 陷阱 | 要开跑的人 |
| [`docs/awlt-proposal.html`](docs/awlt-proposal.html) | AWLT 原文 v5（深度 + 视觉门控） | 背景 |
| [`docs/pplt-proposal.html`](docs/pplt-proposal.html) | PPLT 原文 v6（prefill 并行宽度） | 背景 |
| [`docs/tatt-proposal.html`](docs/tatt-proposal.html) | TATT 原文 v7.1（trajectory 内 TTT） | 背景 |
| [`docs/ltd-report.html`](docs/ltd-report.html) | 上一代方案（LTD，Dial-a-Thought） | 背景 |
| [`docs/feasibility-report.html`](docs/feasibility-report.html) | 最早的可行性调研 | 历史 |
| [`docs/archive/`](docs/archive/) | v1 实验计划、v1.1 技术规划（LTD 线） | 历史 |

## 四条支撑判断

1. **动机有一个可零成本证伪的前提**：多步 latent 推理会让图像注意力衰减（G0）。1 小时能测，不过就停——这是全计划唯一真正的生死闸门。
2. **护城河不是"注意力加权"**，那是 Flamingo 的门控。护城河是 **prospective query**：用当前假设去查图。所以 Q-tent 必须赢 Q-h，否则整个叙事降级。
3. **α 只有一维**（α_s = 1−α_v）。它是可解释的"要不要回看"，不是复杂的分配器。如实写，别包装。
4. **成本比提案小一个量级**：单步是 decode（~25 ms）不是 0.3 s，视觉支路 ~2 ms。1.6 步 ≈ +4–9%，2.5 步 ≈ +10–23%。

## 当前状态

- [x] 可行性调研（LTD 线）→ 方案 v5（AWLT）
- [x] 六处 LTD 修正 + 七条 AWLT 修正（ADR-015~021）
- [x] 设计规格、实验计划、预注册
- [x] 环境与公共模型盘点（底座改判、8×4090 策略）
- [x] tokenizer 预验证（`ĠA`…`ĠX` 单 token）
- [x] 三提案评估与合并决策（ADR-022~025）
- [x] 文献复查：机制新颖性被否，主线改为算力分配律（ADR-026~028）
- [x] 实施规划：模型够用、数据全需下载、**存储是硬阻塞**（ADR-029/030）
- [x] 集群信息入档：1 Mbps 代理、/ssd 配额、/home 单机且已满（ADR-033）
- [ ] **W1：G0 注意力衰减诊断**（不训练，1 小时）
- [ ] W2：基线 SFT + 2500 题集 + 视觉对抗子集
- [ ] W3–W5：S1 + 强制停步 → **H1/H2**
- [ ] W6–W8：S2（门控 + α）
- [ ] W9–W10：α 置换、分题型、基线对决 → **H4/H5**
- [ ] W11–W12：VisRef 对决、写作、开源

## 下一步

见 [`docs/tech-plan.md`](docs/tech-plan.md) 附录 C。最短路径：

1. 在训练容器里确认 8 卡与驱动（当前 shell 看不到 `nvidia-smi`）；
2. 实测 P / D / C / O 四段；
3. **跑 G0**：base 模型强制 1..4 步，画图像注意力质量曲线；
4. 若衰减成立，再补 `α_v=0 恒等性测试`，然后进 S1。

第 3 步决定后面 11 周要不要继续。

## 一句话结论口径

如果 G0 过、H1/H2 过、H4a 过但 H5' 不过，正确表述是：**"判别式多模态任务上，逐步自适应计算分配有效，但'用假设去查图'并不优于'用状态去查图'"**。不要写成"我们提出了假设驱动的视觉推理"。
