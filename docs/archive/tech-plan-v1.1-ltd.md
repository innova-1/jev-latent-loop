# LTD 技术规划 · Dial-a-Thought 决策模型

> 设计规格（怎么造）。实验判据见 [`experiment-plan.md`](experiment-plan.md)，决策依据见 [`decisions.md`](decisions.md)，冻结阈值见 [`prereg.md`](prereg.md)。
>
> 版本 v1.1 · 2026-11-17 · 底座 Qwen2.5-VL-7B-Instruct（主）+ Qwen3.5-9B（同族校验） · 8×RTX 4090 24 GB · 多模态硬约束
>
> 环境与模型清单见 [`env-inventory.md`](env-inventory.md)；底座与并行策略见 ADR-012 / ADR-013 / ADR-014。

---

## 0. 范围

**做**：一个 7B 级多模态判别模型，同一套权重在推理时用**一个标量 κ + 一个硬上限 budget** 调思考强度，扫出精度-延迟前沿。

**不做**（本阶段）：27B 训练、视频、音频、训练期自适应路由、多智能体。

**底座现实**（详见 [`env-inventory.md`](env-inventory.md)）：公共目录里没有 `Qwen3.5-VL-7B`；`Qwen2.5-VL-7B-Instruct-modelscope`（16.6 GB，真权重）是唯一能在 24 GB 卡上 bf16 LoRA 的 7B 多模态；`Qwen3.5-9B`（19.3 GB，原生多模态）只能 QLoRA，作为同族校验臂。

**三条不可让渡的约束**：

1. 多模态全程在环。训练集与主判据集图像样本按 token 数 ≥40%，视觉编码器每样本只跑一次。
2. 可调性来自**同一套权重**。任何需要重训才能换挡的方案都不算达成目标。
3. 停步控制只有一个软旋钮（κ）加一个硬上限（budget）。理由见 ADR-001。

---

## 1. 架构总览

```
输入：system + question + options(A..X) + [image] + "\nAnswer:"
        │
        ├── 视觉塔（冻结，整批只跑一次）──→ image tokens（KV 入缓存）
        └── 文本 tokens ──────────────────┘
                    │
                    ▼
        ┌──────────── prefill（一次）────────────┐
        │  最后位置得到 h_1                      │
        │  ├─ gate:  z = lm_head(h_1)            │
        │  │        p_halt = σ(z[<halt>] − z[<think>])   │
        │  └─ cand:  softmax(z[A..X])  ← t=1 的答案  │
        └────────────────────────────────────────┘
                    │  p_halt ≤ κ 且 t < budget
                    ▼
        ┌──── think 步（每次 1 个 decode step）───┐
        │  新位置输入 x_{t+1} = Scale(h_t)        │  ← 隐藏层回灌（ADR-002）
        │  h_{t+1} = backbone(x_{t+1}; KV cache)  │
        │  gate / cand 同上，读 h_{t+1}           │
        └────────────────────────────────────────┘
                    │  p_halt > κ 或 t = budget
                    ▼
        输出 p_cand（在停步位置读出）+ 轨迹元数据
```

关键点：**t=1 不需要任何 decode**——答案直接从 prefill 最后一个位置的 logits 读出。所以"最低挡"就是 JEV 本身，这正是 latency 公式里 `n−1` 的来源（§8）。

---

## 2. 两个特殊 token 的语义

这是本方案唯一的接口创新，必须定义到没有歧义。

| token | 词表角色 | 是否作为输入 embedding | 用途 |
|---|---|---|---|
| `<think>` | 新增 1 行 embedding + 1 行 lm_head | **否**（回灌的是 h，不是它的 embedding） | 门控读出位；轨迹符号（日志/论文图） |
| `<halt>` | 新增 1 行 embedding + 1 行 lm_head | **否** | 门控读出位；轨迹终止符号 |

- 两个 token 的**唯一计算作用**是提供门控的两个 logit：`p_halt = σ(z_halt − z_think)`。这与报告 §4.1 完全一致。
- 它们**不是**解码出来的 token。理由见 ADR-003：若先解码 `<halt>` 再解码字母，要多 2 个 decode step（约 +40ms，基线的 13%），且字母分布会被条件在 `<halt>` 上，训练/部署产生条件偏移。
- 轨迹（"想了 3 步"）来自元数据，不需要真实解码；需要给人看的 verbose 模式另行提供，代价明确（+2D）。

> 措辞提醒：论文里应写"两个控制 token 定义门控读出"，不要写"模型生成 `<halt>` 后输出答案"。后者与实现不符。

**新 token 落地清单**（踩坑高发区）：

1. `tokenizer.add_special_tokens({"additional_special_tokens": ["<think>", "<halt>"]})`，`model.resize_token_embeddings(len(tok))`。
2. 新行初始化 `N(0, 0.02)`；若 `config.tie_word_embeddings=True` 需先解绑，否则新行训两次。
3. PEFT 必须 `modules_to_save=["embed_tokens", "lm_head"]`，否则新 token 的梯度丢。
4. 字母候选：Qwen 里 `" A"`（带前导空格）与 `"A"` 是两个 id。**统一用带空格形式**，并在 W1 用脚本验证 A–X 24 个字母都是单 token；若有不是，退化为双 token 并记录。
5. 候选 logit 掩码：`p_cand = softmax(z[cand_ids])` 只在合法候选上归一，**不要**对全词表 softmax 再取字母（校准会崩）。

---

## 3. 隐藏层回灌（M2 的落地）

每步把上一步最后位置的 hidden 作为下一位置的输入向量：

```
x_{t+1} = γ ⊙ LN(h_t)        γ 为可学标量，初始值 σ_emb / σ_h
h_{t+1} = Blocks(x_{t+1}; cache ∪ {(k,v) 全部历史})
```

**为什么需要 γ 和 LN**：Qwen 的 final norm 输出 RMS≈1，而 embedding 行 std≈0.02（量级差 50×）。直接把 h 塞进 embedding 位置是严重 OOD，训练会先花很久把它拉回尺度，或者干脆学成常量（退化成 pause token，H1 直接挂）。Coconut 原文能直接回灌是因为其实现里省掉了 final norm 的影响；在我们的栈上必须显式对齐。

监控项（训练日志每 100 步打印）：`‖x_{t+1}‖ / ‖emb_mean‖` 应稳定在 1±0.2；相邻步 `cos(h_t, h_{t+1})` 应 <0.99（否则表征塌缩）。

**位置编码**：回灌位置照常占一个 position id（RoPE 递增），不做特殊处理。

**为什么不用"只循环最后 k 层"**：那是 depth-recurrence（Universal Transformer 式）的省算力做法，与"新增位置 + KV 增长"的 Coconut 式不是同一机制。本方案选后者，单步成本 = 一次完整 decode（§8 已计入 D）。若后续要省，作为独立消融，不混进来。

---

## 4. 停步与输出语义

### 4.1 门控与两个旋钮

```
p_halt = σ(z[<halt>] − z[<think>])          # fp32 计算差值，bf16 下两个相近 logit 相减会抖
halt  ⟺  p_halt > κ  或  t == budget
```

- **κ**：唯一的软旋钮，`κ ∈ (0,1)`。κ→0 几乎必停（≈JEV），κ→1 跑满。
- **budget**：硬上限，`T_max ∈ {1,2,3,4,8}`。
- 报告里的温度 T 在确定性判定下与 τ 等价（`d > T·logit(τ)`），合并进 κ，不再单独暴露（ADR-001）。

### 4.2 两种输出语义

| 语义 | 做法 | 用途 | 成本 |
|---|---|---|---|
| **halt-and-answer**（默认） | 在停步位置直接读 `p_cand` | 产品路径、所有主表 | P+(n−1)D |
| ensemble | 跑满 budget，按 `w_t` 加权混合各步 `p_cand` | 只作精度上界参考 | P+(T−1)D |

训练目标与部署语义必须配对：主训 L_step（逐步 CE）→ 部署 halt-and-answer 一致；若训练用 L_mix（混合 CE），部署必须用 ensemble，否则校准错位（ADR-004）。

---

## 5. 训练

### 5.1 阶段划分

| 阶段 | 目标 | 是否含门控 | 产物 |
|---|---|---|---|
| S0 | 学会"想 k 步再答"，k 服从 t\* | 否 | 强制停步可扫的深度模型（**H1/H2 在此判定**） |
| S1a | 门控预热：BCE 拟合 `1[t ≥ t*]` | 是 | 非塌陷的初始门控 |
| S1b | PonderNet 联合微调 + budget 条件化 | 是 | 可调模型 + κ 标定表 |
| S2 | κ 标定（dev 上按目标 p50 选 κ） | — | 部署配置表（不重训） |

**为什么 S1a 必须先做**：从随机初始化直接跑 PonderNet，几何先验 + ponder cost 会把 p_halt 推到边界（要么恒停要么恒不停），这是 F1/F3 的主因。先用 t\* 监督把门控放到"大致知道哪题该停"，再让 PonderNet 调边界，收敛快且稳。

### 5.2 S0 · 变步长 SFT

```
格式（训练脚手架，仅用于算 CE 的位置）：
  <prompt> Answer:  →  [think]×k  →  [halt]  →  letter
监督：只有 letter 位置的 CE 计入（think/halt 位置不计）
k 采样：k ~ t*(x) 的分类分布（不是固定值），并强制 15% 的 k=1 样本
loss：L = CE(p_cand(cand_ids), y) 只在 letter 位置
```

- 若 S0 用固定 k，门控从"恒 4 步"先验出发，S1 几乎必然塌陷（见 F1）。
- 15% 的 k=1 是给低挡保命：H4 里"低挡不比基线差 3pp"这条靠它。

超参起点：LoRA r=16（q/k/v/o + gate/up/down），lr 1e-4，cosine，warmup 3%，有效 batch 32，bf16，2 epoch，梯度检查点开。

### 5.3 S1 · 门控

**S1a（预热，约 20% 步数）**

```
L_gate = BCE(p_halt_t, 1[t ≥ t*])      对 t=1..min(t*, T_max)
样本筛选：t* = T_max+1（怎么想都错）的样本剔除——否则模型学到"永不 halt"
```

**S1b（联合）**

```
q_t   = remain_t · p_halt_t                 # 停在第 t 步的概率
L_cls = Σ_t w_t · CE(p_cand_t, y)          # w_t = q_t 归一化
L_kl  = KL( q ‖ Geom(λ) 截断到 T_max 后重归一 )
L_pon = Σ_t t · q_t
L     = L_cls + β·L_kl + γ·L_pon + δ·L_gate + ε·L_replay

起点：λ=0.5（未截断均值 2.0 步；被 budget=4 强制截断后有效均值 ≈1.87）、β=0.1→0.5 warmup、
      γ: 0→0.05 线性、δ=0.2 衰减到 0.02、ε=0.2（S0 数据回放）
```

- `L_gate` 保留一个小权重做锚，防止 PonderNet 把门控推回边界。
- **训练时绝不 break**：跑满当前 budget 对应的 T_max，否则 q 的质量不归一，KL 无意义（ADR-006）。
- budget 条件化：输入前缀加文本 `<budget=K>`（**不新增词表**，ADR-005），每 batch 采样 K∈{1,2,3,4,8}。

### 5.4 标签 t\*

`t*(x)` = 首次答对且此后不再答错的最小步数，来自 S0 模型的强制停步扫描。

- **必须交叉拟合**：训练池按来源分组切 A/B；A 上训 S0、B 上标 t\*，再互换。同一份数据既训循环又标 t\* 会让门控学到自我确认信号，H3 假通过。
- 记录 `t* = T_max+1` 的比例（"怎么想都错"），它是 H1 上限的直接证据：若该比例 >40%，深度收益本身就到顶了。

---

## 6. 数据

### 6.1 Schema（JSONL，一行一题）

```json
{
  "id": "tool-000123",
  "system": "You are a tool router.",
  "question": "User asks to summarize a page that is not loaded.",
  "options": [{"label": "A", "text": "search_web"}, {"label": "B", "text": "read_file"}],
  "image": "images/000123.png",
  "answer": "A",
  "meta": {
    "source": "synthetic|public|mined",
    "modality": "text|chart|screenshot|document",
    "difficulty": 2,
    "t_star": 3,
    "n_text_tokens": 210,
    "n_image_tokens": 448,
    "p_ms": 151.2, "d_ms": 20.4
  }
}
```

约束：候选 2–24 个；`answer` 必须在 `options` 内；图像可选；`p_ms/d_ms` 由 E0 回填，供 H6 回归用。

### 6.2 配比（按 token 数）

| 来源 | 样本 | 模态 | 占比目标 |
|---|---|---|---|
| 多模态多选 CoT | 75k | 图+文 | 主体 |
| 合成多选（程序化） | 30k | 文 60% / 图 40% | 控难度、无污染 |
| 纯文本多选 CoT | 50k | 文 | ≤40% |
| 失败挖掘 | 10k | 图+文 | hard 子集 |

W1 结束时必须用脚本核对：图像样本 token 占比 ≥40%。不达标就补合成图像题，不许"先文本跑通"。

### 6.3 预处理

- 视觉：分辨率按长边 ≤1280、token 数上限 1024；超长截图做纵向切片，记录切片数。
- 只跑一次视觉塔，KV 复用；同一 batch 内图像尺寸不一致时按 token 数排序分桶以减少 padding。
- 候选顺序随机打乱（每 epoch 重洗），防止位置偏置。

---

## 7. 评测协议

### 7.1 三条曲线（主图）

1. **深度前沿**：强制停步 t=1..4（忽略门控），一条 Acc-latency 曲线。
2. **采样前沿**：同底座独立采样 K=1..5 后平均候选分布，一条曲线。
3. **模型阶梯**：4B / 9B / 27B 直出，若干点。

主图 = 三条画在同一坐标（x=p50 延迟，y=Acc），带 95% CI 带。**单条曲线无法回答"凭什么不用采样"**（ADR-007）。

### 7.2 自适应溢价（H3）

同一批样本、同一份步数直方图，三方对照：随机分配 / 门控分配 / oracle(t\*)。判据见 prereg。

### 7.3 基线

全局挡位（强制 t）、cascade（t=1 的 margin 低于阈值再续一步）、采样投票、更大底座、层间早退。逐项同延迟比较，按 P/D 三分层报。

### 7.4 统计

主判据集 ≥2500 题；3 种子；配对 McNemar + 10k paired bootstrap；MDE ≈1.2pp。JevBench 231 只作锚点。

---

## 8. 成本模型

```
L(1)  = P + O                    # 纯 prefill，答案从最后位置读出
L(n)  = P + (n−1)·D + O          # n−1 次 think decode
ratio(n) = 1 + (n−1)·D/P         # 相对最低挡
K 次采样 ≈ K·(P + O)             # 每次采样都是一次完整 prefill
```

| 场景 | P | D | P/D | n=4 | n=8 | 3 次采样 | 4 步/3 采样 |
|---|---|---|---|---|---|---|---|
| 纯文本短问（~700 tok） | 150–200 ms | 22–26 ms | ~7–8 | 1.41× | 1.90× | 3.0× | 0.47 |
| 图表（~450 图 token） | 240–300 ms | 22–26 ms | ~10–11 | 1.30× | 1.55× | 3.0× | 0.43 |
| 网页截图（~1100 图 token） | 380–450 ms | 22–26 ms | ~16–17 | 1.18× | 1.42× | 3.0× | 0.39 |

（7B bf16、单卡 4090、batch 1 的规格推算；E0 必须用 `nvidia-smi` 可用的环境实测替换。O 在比较中约掉。）

**注意绝对延迟**：4090 上 1.6k token 的截图 prompt 光 prefill 就 0.4 s 量级，**报告的"0.3 s"在本机不可复现**。所以本工作一律报相对倍率与吞吐，不逐字对齐厂商延迟数字（ADR-014）。

**三个直接推论**：

1. 深度在成本上几乎总便宜于采样——所以竞争不在成本，在**同算力下的精度效率**（一次深想 vs K 次浅想）。这是本工作的核心科学问题。
2. 高 budget 只在图像重的题上可接受：n=8 时文本 2.75×、截图 1.54×。**T_max=8 的合理性完全取决于多模态占比**，这是保留多模态的第二个硬理由。
3. 相对"换大模型"（P、D 同时放大 ~2.5×），深度的成本几乎不动。P/D 越大的题，深度相对越划算 → H6 的斜率假设。

---

## 9. 工程实现

| 项 | 做法 | 坑 |
|---|---|---|
| KV cache | `DynamicCache`，每步 append 1 个位置 | 回灌时须手动构造 `inputs_embeds`，`position_ids` 要连续递增 |
| 变量步数批处理 | 按 `budget` 分组；同组内跑满组内最大步、用 mask 计损失 | 逐样本不同步数在 batch 内会 padding 浪费，`effective_speedup` 必须实测 |
| 视觉缓存 | 图像 KV 只算一次，跨 think 步复用 | 切片截图要保证切片 KV 顺序稳定 |
| 数值 | 门控差值用 fp32；softmax 用 fp32 | bf16 下两个相近 logit 相减抖动会让 p_halt 乱跳 |
| 确定性 | 固定种子、dropout=0、关闭 TF32 混用（评测时） | 否则 1pp 级差异不可复现 |
| 新 token | 见 §2 清单 5 条 | PEFT 漏 `modules_to_save` 是最常见的"训了没用" |
| lm-eval 兼容 | 自定义 task 配置，`loglikelihood` 取候选字母 logit | 默认 handler 会 decode 整句，语义不符 |

### 9.1 并行与精度（8×4090 专属，ADR-013）

| 策略 | 为什么 | 代价 |
|---|---|---|
| **DDP + LoRA**（采用） | 每卡一份完整底座，只同步 LoRA 梯度（~40 M，bf16 约 80 MB/步），PCIe 完全够 | 每卡都要放完整权重，7B 上限 |
| 禁 TP | 4090 无 NVLink、P2P 关闭；TP 每层两次 all-reduce 走 PCIe，7B 会掉到 30% 以下效率 | — |
| 禁 FSDP 全分片 | 每步 all-gather 14 GB 走 PCIe ≈ 1 s/step，比单卡还慢 | — |
| 消融期一卡一配置 | 总吞吐与 DDP 相当，但一次出 8 个结果，适合扫描 | 每个配置慢 8×，仅适合小规模 |
| 27B 只做 4 bit 推理 | bf16 需 55 GB，两卡 TP 不可行 | 比 7B 慢 2–3×，只跑一个点 |

显存账（7B bf16）：权重 16.6 GB + LoRA/优化器 ~0.5 GB + 激活（seq 1536、梯度检查点）2–4 GB ≈ **19–21 GB**。seq 上到 2048 会 OOM，所以 §5.2 的 1.2k 平均长度是硬约束，不是口味。

---

## 10. 算力、排程、交付

| 阶段 | 周 | 内容 | 闸门 | 节点·h（8×4090） |
|---|---|---|---|---|
| P0 | W1 | E0（P/D 实测）+ 数据管道 + 2500 题集 + 72h 多模态 mini loop | 锚点复现 | 20 |
| P1 | W2–W3 | S0 + 强制停步扫描 + 前沿 | **H1 / H2** | 20 |
| P2 | W4–W6 | S1a/S1b + 机制消融 | — | 45 |
| P3 | W7–W8 | 溢价、budget、基线对决、多模态斜率 | **H3 / H4 / H5 / H6** | 25 |
| P4 | W9–W10 | 稳健性、系统、写作、开源 | — | 15 |

合计 **125 节点·h**（含重跑上限 180）。这是按 8 卡 DDP、7B bf16 LoRA、seq≤1536、~10k tok/s 节点吞吐推的，单次 S0 约 10–12 h、单次 S1 约 4 h、一次全量 κ 扫描约 1 h。

**算力不是关键路径**：10 周里节点理论可用 1680 h，计划只用 125 h（≈7%）。瓶颈是数据（t\* 标注 + 2500 题集）与 H1/H2 的判读，所以排程不按算力排，按闸门排。

交付物：权重（LoRA 适配器 + 合并版）、推理库（`ltd_forward(input, kappa, budget)`）、κ 标定表、评测脚本、论文图 1 的生成脚本。

---

## 11. 风险与对策

| ID | 风险 | 触发信号 | 对策 |
|---|---|---|---|
| R1 | 回灌尺度失配，退化成 pause token | `‖x‖/‖emb‖` 偏离 1 超过 0.2；cos(h_t,h_{t+1})>0.99 | 调 γ 初始化；加 LN；必要时对 h 做一次线性投影 |
| R2 | 门控塌陷 | p_halt 方差≈0 | 回到 S1a 只训 BCE；加大 δ；检查 t\* 标注 |
| R3 | 低挡掉点 | t=1 比基线低 >3pp | 提高 k=1 样本到 25%；budget 条件化；低挡改 2 步 |
| R4 | budget 成捷径 | budget-shuffle 落差 >3pp | 砍 budget token，只留 κ |
| R5 | 变量步数毁吞吐 | effective_speedup<0.5 | 按档位分组批；服务侧固定档 |
| R6 | 图像 token 挤爆上下文 | 截图截断率>5% | 降分辨率/切片；单列截图层延迟 |
| R7 | 字母非单 token | W1 检查失败 | 改双 token 或加专用字母 token |
| R8 | 前沿凹陷（t=2 更差） | 中间挡低于两端 | 查 k 分布与 t\* 质量；只发布端点 |
| R9 | 污染 | paraphrase 落差>8pp | 该题移出主表，重跑 H1 |

---

## 附录 A · 公式汇总

```
p_halt      = σ(z[<halt>] − z[<think>])                  (fp32)
halt        ⟺ p_halt > κ  ∨  t = budget
q_t         = p_halt_t · Π_{s<t}(1 − p_halt_s)
L_cls       = Σ_t ŵ_t · CE(p_cand_t, y)
L_kl        = KL(q ‖ Geom(λ)|_{≤T_max})
L_gate      = BCE(p_halt_t, 1[t ≥ t*])
L(1)        = P + O
L(n)        = P + (n−1)D + O
```

## 附录 B · 与 LTD 报告的差异

| 项 | 报告 | 本规划 | 依据 |
|---|---|---|---|
| 旋钮 | τ、T、budget 三个独立 | κ、budget 两个 | ADR-001（τ/T 数学等价） |
| 循环输入 | `emb(<think>)` | 隐藏层回灌 + 尺度对齐 | ADR-002（报告实为 pause token） |
| halt 语义 | 解码 `<halt>` 再出字母 | 同位置读出（两 token 只做门控） | ADR-003（省 2D，消除条件偏移） |
| loss | §4.6 与 §4.5 两种 | L_step 主、L_mix 对照 | ADR-004 |
| 门控参数 | "不加新参数" | 复用 lm_head（新行仅 4d） | ADR-008 |
| budget | `<budget=K>` 特殊 token | 文本前缀 | ADR-005 |
| 主图 | 单条 Pareto 曲线 | 三条前沿对比 | ADR-007 |

## 附录 C · W1 检查清单

- [x] A–X 24 字母均为单 token（带前导空格）——已在 3 个 tokenizer 的 `vocab.json` 里查过，`ĠA`…`ĠX` 全部存在（见 env-inventory §6）
- [ ] 新 token 可用、`modules_to_save` 生效（梯度非空验证）
- [ ] P、D、O、视觉编码耗时四段实测，写入 `bench/pd_profile.json`
- [ ] 2500 题集划分完成，与 JevBench test 去重通过
- [ ] 图像样本 token 占比 ≥40% 核对通过
- [ ] 72h mini loop：halt 不塌陷、难题步数 > 简单题、κ 扫描有曲线
- [ ] 回灌尺度监控项就位
