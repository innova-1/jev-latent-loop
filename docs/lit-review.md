# 相关文献复查（2026-11-23）

> 目的：在投入 12 周之前，确认 AWLT / PPLT 的机制是否已被做过。
> 结论：**两个方案的机制新颖性都不成立，场景新颖性还在。** 计划必须从"新机制"改为"新问题 + 可预测的规律"。

检索方式：arXiv / ACL Anthology / Semantic Scholar，关键词覆盖 latent reasoning、parallel test-time compute、visual refocusing、filler tokens、decision models。

---

## 1. 直接冲击 AWLT 的工作

### 1.1 CVRR：Reason Through the Latent! Making Latent Visual Reasoning Necessary

Park, Jung, Kang · [arXiv:2609.06746](https://arxiv.org/abs/2609.06746) · 2026-09

**做了什么**：Causal Visual Recurrent Reasoning。从"VLM 已消化图像后的 question hidden state"初始化递归，**每步重复更新该状态，并重新读取同一份固定视觉证据**；解码前把视觉状态与原始多模态 KV cache 全部移除，使"只有最终递归状态携带图像信息"成为硬约束。

**结果**：在 V\*、MMVP、BLINK、MME-RealWorld-Lite 上，这个严格接口下仍保持强性能；同类 latent reasoner 在同约束下重训也达不到。因果干预显示：固定问题时预测对递归内容敏感；持续存在的视觉证据**因果地修正递归轨迹**。

**对我们的影响**：
- AWLT 的"每步 latent 迭代时重新对齐视觉" = CVRR 的无门控版本，**已被做过，而且做得更严格**（他们还堵死了所有 image-conditioned 旁路）。
- AWLT 剩余的差异只有两点：(a) α_v 是学出来的门，而 CVRR 是无条件每步重读；(b) query 来自 tentative decision。两点都是"在已有机制上加一个可学开关"。
- 更麻烦的是：CVRR 证明"无条件重读"已经有效，那么 α 门控的价值必须是"**比无条件更好**"，否则就是负贡献（少读 = 信息更少）。这把 AWLT 的判据从"有没有用"改成了"比无条件强多少"，难度更高。

### 1.2 "More Thinking, Less Seeing?"：动机引用需要改口径

实际标题是 **"More Thinking, Less Seeing? Assessing Amplified Hallucination in Multimodal Reasoning Models"**。它主张的是**长推理会放大幻觉**，不是"注意力权重逐步衰减"——后者是我们的解释，不是它的直接测量。

**影响**：G0 诊断不能引用它作为"注意力一定衰减"的证据。G0 仍要做，但定位改为"**在我们这个设定下测衰减**"，而不是"验证已有结论"。

### 1.3 Flamingo：门控交叉注意力是标准件

gated cross-attention 到视觉特征 + tanh 门，是 Flamingo 的原始设计，而且门是**逐层逐 token**的，比 AWLT 的逐步标量 α 更细。

**影响**：α 不能作为贡献点。只能作为"在递归潜空间里，门控是否有额外价值"的分析变量。

---

## 2. 直接冲击 PPLT 的工作

### 2.1 ParaThinker：宽度 > 深度，已被明确主张

Wen et al. · [arXiv:2509.04475](https://arxiv.org/abs/2509.04475) · 2025-08

**做了什么**：训练 LLM **并行生成多条推理路径**，再综合成最终答案。8 条并行路径时，1.5B 模型平均 +12.3%、7B +7.5%，**延迟只增加 7.1%**。

**关键句**（原摘要）："scaling compute in parallel (width) is a more effective and efficient way to superior reasoning than simply scaling sequentially (depth)"。

**影响**：PPLT 的核心叙事——"宽度比深度划算"——**已经被一句更响的话占了**，而且他们有 8 条路径 + 综合器的完整证据。PPLT 只能主张"在 latent、判别式、单次 forward 的设定下也成立"，这是 setting claim，不是 paradigm claim。

### 2.2 PCCoT：并行潜思考，已经做过且省 50% 时间

Wu, Teng, Tu · [EMNLP 2025](https://aclanthology.org/2025.emnlp-main.47/) · 连续 CoT 上用 **Jacobi 迭代**并行更新 latent thought tokens（而非串行），**训练与推理时间各省近 50%**，选对迭代次数可持平或更好，训练更稳。

**影响**：这是与 PPLT 最近的一篇。"并行代替串行更新潜思考、精度不掉、时间大省"已经被验证。差异只剩：PCCoT 是生成式 + 迭代 R 轮；PPLT 是判别式 + 单次 prefill + 无迭代。

**但这也指出了一个我们漏掉的设计维度**：PCCoT 的精度来自**多轮迭代**（R>1），而 PPLT 是 R=1。也就是说"并行"本身不是全部，**(宽度 K, 轮数 R)** 才是完整的设计空间。这反而是个机会，见 §4。

### 2.3 Filler tokens：无监督 slot 只对"可并行化的计算"有效

Pfau et al. · "Let's Think Dot by Dot" · [arXiv:2404.15758](https://arxiv.org/html/2404.15758)

**结论**：filler token 能让模型完成**可并行化**的子计算（index-select、pointer-chasing 这类"一次前向就能算完"的任务），但对需要串行推导的任务无效；而且模型**不会自发利用**这些位置，必须训练。

**影响（双面）**：
- 坏消息：PPLT 的 slot 是无监督的，若任务需要串行推导，slot 会被浪费——这正是 PPLT 最大风险的文献版。
- 好消息：**判别决策恰好是 index-select 类任务**（在候选集里选出匹配项），理论上正落在 filler token 有效的区间。这给了一个**有文献支撑的预测**，而不是"试试看"。

### 2.4 Latent state 的组织方式有理论工作

"How Should Reasoning Be Organized in a Transformer's Latent Space?" · [arXiv:2609.13747](https://arxiv.org/abs/2609.13747) · 2026-09

**结论**：在 superposition 视角下，**累积保留所有到达状态（等权）比只保留 frontier 状态更优**——同样 hidden 宽度下能保留更多中间状态；等权在未知未来 query 时最优。实验在 2 层与 GPT-2 上验证。

**影响**：为"多 slot / 累积状态"提供了理论支持（对我们有利），但也说明这类问题已经在被理论化，纯工程叙事会显得单薄。

---

## 3. 可行性重估

| 维度 | 原判断 | 复查后 | 依据 |
|---|---|---|---|
| AWLT 机制新颖性 | 中高（prospective query + 门控回看） | **低** | CVRR 已做无门控版且更严格；Flamingo 已有门控 |
| AWLT 场景新颖性 | 中 | 中 | 判别式 + 延迟约束仍无人做 |
| PPLT 机制新颖性 | 中（slot + selection） | **低** | PCCoT 已做并行潜思考；ParaThinker 已主张宽度>深度；filler tokens 已划清边界 |
| PPLT 场景新颖性 | 中高（单次 forward、vLLM 友好） | 中高 | 判别式 + 近零延迟 + 吞吐友好，确实是空的 |
| 合并后的"宽度 vs 深度"主线 | 高 | **中低** | 该问题在生成式设定已被两篇回答；我们只能做"判别式设定下是否也不同" |
| 工程可行性 | 高 | 高 | 75–90 节点·h，8×4090 够 |
| 顶会概率（乐观估计） | 55–75% | **30–45%** | 机制增量 + 设定迁移，审稿人会问"和 PCCoT/ParaThinker 的区别只剩场景？" |

**一句话**：技术上完全可做，但按原叙事写出来会被审稿人判为"把已知结论搬到新场景"。要救，必须换问题。

---

## 4. 换问题：从"新机制"到"可预测的算力分配律"

被文献逼出来的唯一空位：**没有人回答"判别式决策模型的算力应该怎么分配"**，而这个问题有一个非平凡的答案，因为决策模型和生成模型有三个结构性差异：

1. **输出是一个 token**（候选字母），不是长序列 → 深度的边际收益结构与 CoT 完全不同。
2. **任务里混着两类子计算**：候选比较（可并行，index-select 类）与组合推导（串行）。filler token 的结论说明这两类对"宽度"的反应应该相反。
3. **延迟由 prefill 主导**（尤其多模态），所以"宽度几乎免费、串行深度不免费"——这个成本结构在生成式设定里不存在（那里每一步都是 decode）。

于是可以提出一个**可预测的规律**，而不是"我们的方法更好"：

> 给定输入的重预填比 P/D 与候选相似度，最优算力分配在 (宽度 K, 轮数 R) 平面上有可预测的位置：候选比较型题目应由宽度吃下，组合型题目必须靠轮数/深度；且 P/D 越大，宽度的相对成本越低。

两个可检验的推论：

- **推论 1（任务侧）**：宽度增益 ∝ 候选相似度/候选数，与组合深度（t\*）负相关。
- **推论 2（成本侧）**：同一精度下，最优 K/R 随 P/D 单调右移（图越重，越该用宽度）。

这两条都能被证伪，而且都不依赖"我们发明了新机制"。

### 4.1 修订后的设计：(K, R) 二维网格

| 配置 | K（并行槽位） | R（迭代轮数） | 等价于 |
|---|---|---|---|
| 基线 | 0 | 1 | 纯 SFT |
| 深度极 | 1 | n | AWLT / Coconut 式回灌 |
| 宽度极 | K | 1 | PPLT |
| 并行精炼 | K | R | PCCoT 式 Jacobi（判别版） |

- 主表：8 个 (K,R) 点，等 FLOPs 分组比较。
- 关键新点：**R>1 且 K>1** 这一格在判别式设定下没人做过，而它正是 PCCoT 在生成式设定里成功的那个机制。
- AWLT 的 α 与 prospective query 降级为"在最优 (K,R) 点上，门控/query 是否还有增量"的 A/B，不再是主贡献。

### 4.2 判据与死法

| 结果 | 含义 | 处理 |
|---|---|---|
| 宽度在候选相似子集显著涨、组合子集不涨 | 推论 1 成立 | 主结论 |
| 宽度全面不涨（filler token 结论复现） | 决策任务不需要额外计算 | 强负结果，也值得发 |
| R>1 才能涨 | 深度/迭代不可替代，PPLT 死 | 回到深度线（AWLT 的 α 保留） |
| (K,R) 面是平的 | 判别式模型对算力不敏感 | 这是对 JEV 生态最重要的负结果 |

---

## 5. 对计划的修订

1. **撤掉"新范式"叙事**。标题从 "Prefill-Parallel Latent Thinking" 改为围绕"算力分配律 / 何时该宽、何时该深"。
2. **必须在 related work 里正面处理 PCCoT、ParaThinker、CVRR、filler tokens**，逐一说明差异（判别式、单次读出、近零延迟、多模态）。
3. **加一个 R 维度**。原 PPLT 只有 R=1，正好漏掉了 PCCoT 证明有效的那个机制。
4. **G0 改口径**：不再声称"验证注意力衰减"，改为"测本设定下的视觉证据依赖度"（可用 CVRR 的因果干预思路：遮掉视觉 KV 后预测变化多少）。
5. **CVRR 式无条件重读必须作为对照臂**。AWLT 的 α 只有在"赢过无条件重读"时才算贡献。
6. **ParaThinker 式文本并行作为基线**：同延迟下，文本多路径 + 综合 vs 潜空间宽度，谁赢。这一条能直接回答"潜空间宽度是否必要"。

代价：12 周的计划基本不变（网格比三臂多 3–4 个点，+15 节点·h），但**论文定位从"方法"变成"规律 + 负结果"**。风险更低，天花板也更低。
