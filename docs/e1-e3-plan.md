# LoRA 与 AWLT 实施方案（E1 / E3）

> 2026-11-24 · 基线已定，进入训练阶段
>
> **基线（E0，已确认）**：Qwen3-VL-2B-Instruct + 官方 MMMU 生成式评测
> - 采样 816 条 **50.00%**，贪心 **49.14%**
> - 未截断子集（535 条）**58.5%** —— 模型真实水平
> - 截断子集（281 条）31.3% —— 拖低总分的唯一原因
>
> 所有训练实验沿用**同一套评测**（vLLM 贪心，max_tokens 1024，prompt = Figure 10 格式），保证可比。

---

## 0. 先说三个设计决定

### 决定 1：训练目标用「答案位置 CE」，不是生成

判据：模型在 `Answer:` 位置对 `ĠA/ĠB/...` 的 logits argmax 是否正确。

理由：
- 决策模型的实际用法就是一次前向出分布
- 训练 loss 与评测口径一致（后续 PPLT/AWLT 都是在这个位置上加 slot / 回灌）
- 生成式作为**补充评测**（贪心 + max_tokens 1024），两者都报

### 决定 2：训练集 = MMMU test split（10,500 条中的 MCQ 部分）

按你之前的要求，**只用 test split**，validation 只用于评测。

### 决定 3：AWLT 的视觉支路不动 Qwen3-VL 主干

Qwen3-VL 用 DeepStack（多层视觉注入 LLM 前三层），内部结构比 Qwen2.5-VL 复杂。直接改它的最后一层风险高。

**我打算的做法**：把视觉支路放在**循环状态之上**，即：
```
h_t = 回灌得到的隐藏状态
Δ_t = W_o · CrossAttn(W_q·LN(h_t), K_img, V_img)   # 复用已缓存图像 KV
h'_t = h_t + α_v·Δ_t
```
其中 `K_img/V_img` 从**视觉塔输出**直接取（不走主干各层），这样完全绕开 DeepStack 的内部结构。

> ⚠️ 这是一个**待你确认的设计选择**，因为实现上比"复用主干某层 KV"要多写一个投影层。

---

## 1. E1 · LoRA SFT 基线

| 项 | 设置 |
|---|---|
| 底座 | Qwen3-VL-2B-Instruct（`/ssd/yanjc/models/Qwen3-VL-2B-Instruct`） |
| 数据 | MMMU test split，multiple-choice，约 10,000 条 |
| 格式 | `Question: ... / Option: / (A) ... / Answer:` → 目标 token 是字母 |
| Loss | 只在答案位置算 CE |
| 可训参数 | LoRA r=16，target = q/k/v/o + gate/up/down，约 12 M |
| 超参 | lr 1e-4，cosine，warmup 5%，batch 1×grad_accum 8，2 epoch，bf16 |
| 显存 | 约 12–14 GB（可单卡） |
| 耗时 | 约 10,000 步 × 8 卡 = **3–4 小时**（单卡约 12 h） |
| **判据** | 生成式准确率 ≥ E0 + 5pp（即 ≥ 55%），且 logits 准确率同向提升 |

产物：`/ssd/yanjc/models/ckpt_e1_lora/`

---

## 2. E3 · AWLT（在 E1 的 LoRA 之上）

### 2.1 结构

```
[prefill] → h_1（末位）
loop t = 1..T:
    cand_t = softmax(lm_head(h_t)[A..X])
    α_v    = σ(gate(h_t))                       # 1 个标量
    x_{t+1} = γ·LN(h_t)                          # 隐层回灌（新的输入位置）
    h_{t+1} = Block(x_{t+1}; cache) + α_v·W_o·CrossAttn(W_q·LN(h_t), K_img, V_img)
```

- `W_q/W_o`：新增，d×d 各一份，约 **7 M**（2B 模型 d≈2048）
- `gate`：2 层 MLP，约 **8 K**
- `γ`：1 个标量
- 图像 KV：从视觉塔输出投影一次，**整轮复用**

### 2.2 变体（按优先级）

| 变体 | 说明 | 判据 |
|---|---|---|
| E3-n2 | 回灌 2 步，α_v 可学 | vs E1 |
| E3-n4 | 回灌 4 步 | vs E3-n2 看是否有边际收益 |
| E3-n4-noV | n=4 但 α_v≡0（纯回灌） | 分离"深度"与"回看视觉"的贡献 |

### 2.3 判据

- **相对 E1 提升 ≥ 2pp** 才算 AWLT 有效
- `E3-n4 − E3-n4-noV ≥ 1pp` 才算"视觉门控"有贡献
- 时延：n=4 相对 n=1 的倍率（用 P/D 实测）

### 2.4 耗时

训练：3 组 × 约 5 小时 = 15 小时（单卡）；评测每组 15 分钟。

---

## 3. 排期

| 阶段 | 内容 | 预计 | 卡 |
|---|---|---|---|
| **S1** | 写 `train_lora.py`（E1） | 1–2 h 编码 | — |
| **S2** | 跑 E1 训练 + 评测 | 4–6 h | 1 |
| **S3** | 写 `model_awlt.py` + 训练脚本 | 2–3 h 编码 | — |
| **S4** | 跑 E3-n2 / n4 / n4-noV + 评测 | 15 h | 1 |
| **S5** | 汇总对照表 | 1 h | — |

总计约 **2 天**（编码 4 h + 训练 20 h）。

---

## 4. 需要你确认的事项

| # | 事项 | 我的建议 |
|---|---|---|
| 1 | **AWLT 视觉支路接在哪里**：绕开主干取视觉塔输出（简单、稳）还是深入 Qwen3-VL 最后一层（更"原生"、风险高） | 绕开主干 |
| 2 | **训练集规模**：MMMU test 全量 10,500 还是抽样 5,000 | 全量 |
| 3 | **E3 的评测口径**：用生成式（与 E0 一致，慢）还是 logits（快，但和 E0 的 50% 不可直接比） | 两者都报，生成式作主判据 |
| 4 | **AWLT 迭代步数**：n=2 和 n=4 都跑，还是只跑 n=4 | 两个都跑，n=2 用于看边际收益 |

---

## 5. 代码清单

| 脚本 | 作用 |
|---|---|
| `scripts/prepare_mmmu_train.py` | 从 `raw/mmmu_official/*/test-*.parquet` 生成训练 JSONL（MCQ） |
| `scripts/train_lora.py` | 通用训练入口，`--mode sft|pplt|awlt` |
| `scripts/model_awlt.py` | 回灌 + 视觉门控支路的可训练模块 |
| `scripts/eval_vllm.py` | 已有；训练后评测复用 |
| `scripts/eval_logits.py` | 训练后 logits 位置评测（复用 `eval_baseline.py` 的 fig_letter） |
