# 实施规划（对照真实模型与数据）

> 2026-11-23 · 目标：把 (K,R) 算力分配研究落到**这台机器上真实能跑的东西**。
> 前置：研究问题与判据见 [`portfolio.md`](portfolio.md) §8，文献依据见 [`lit-review.md`](lit-review.md)。
> 结论先行：**模型够用，数据要全部下载，存储是唯一硬阻塞。**

---

## 0 · 四个硬约束（先看这个）

> 集群细节见 [`cluster.md`](cluster.md)。这里只列会改变方案的。

| # | 约束 | 实况 | 影响 |
|---|---|---|---|
| 1 | **`/home` 已满** | `/dev/sda3 5.4T 5.1T 4.7G 100%` | workspace 只剩 4.7 GB：能放代码 + LoRA（每个 ~150 MB）+ JSONL，**放不下图片和 7B 权重副本** |
| 2 | **公共盘只读** | `/ssd`、`/hdd`、`/mnt/nvme_share` 在本 shell 里是 `ro`（`Read-only file system`） | 不能就地下载数据/写 checkpoint |
| 3 | **你的目录是空的** | `/hdd/yanjc`、`/mnt/nvme_share/yanjc`、`/ssd/yanjc` 都存在、属主 `yanjc`、内容为空 | 从普通 shell 应该可写；需要你确认，或给一次性提权 |

| 4 | **只有 1 Mbps 代理，且无直连** | 关闭代理后 `huggingface.co` 与 `hf-mirror.com` 都 `Connection refused` | 数据总体积必须压在 ~1.7 GB；TextVQA/DocVQA/Mind2Web 全部出局 |

**处置**：
- **按同组惯例落位**：`/ssd/yanjc/{project/awlt, Data/awlt, results/awlt, log/awlt, hf_cache, models(软链)}`（见 [`cluster.md`](cluster.md) §2.0）。不再用 `/mnt/nvme_share`，旧盘默认不开权限。
- 大件原图与 ckpt 备份 → `/hdd/yanjc/awlt_backup`（无限额）。
- conda 环境 → `/mnt/nvme_share/yanjc/envs`（若开权限；`/ssd` 小文件读慢，import 会明显拖慢）。
- **我写不了 `/ssd`**（挂载是 ro），所以：脚本我写，**首次执行与下载由你在自己的 shell 里跑**。

---

## 1 · 模型：够用，但要按显存分工

全部在 `/ssd/common/LLMs`，只读可用（详见 [`env-inventory.md`](env-inventory.md)）。

| 模型 | 磁盘 | bf16 权重 | 24 GB 上可做的 | 在计划里的角色 |
|---|---|---|---|---|
| `Qwen2.5-VL-3B-Instruct` | 7.5 GB | ~7 GB | bf16 LoRA，seq 1.5k 约 11 GB | **主底座**（8 个 (K,R) 配置全在这上面跑） |
| `gemma-3-4b-it` | 8.6 GB | ~8.6 GB | bf16 LoRA，seq 1.5k 约 13 GB | **跨家族确认**（3 个最优配置） |
| `OpenGVLab-InternVL2_5-1B` | 1.9 GB | ~1.9 GB | 宽裕 | 冒烟 / 管道联调 / 规模阶梯最低点 |
| `Qwen3.5-9B` | 19.3 GB | ~19 GB | 仅 QLoRA NF4 | **仅推理**的规模点（9B），不训练 |
| `Qwen3.8-27B` | 55.6 GB | 放不下 | 4 bit ≈15 GB，慢 2–3× | **仅推理**的规模点（27B） |
| `Qwen3-4B` | 8.0 GB | ~8 GB | — | ❌ **纯文本**（`Qwen3ForCausalLM`），不能当多模态底座 |
| `Qwen3.5-2B` / `Qwen3.5-0.8B` | — | — | — | ❌ 目录权限 700、属主 nobody，**读取被拒** |
| `Qwen2.5-VL-7B-Instruct` | 12 MB | — | — | ❌ LFS 指针 |

**结论：5B 以下真正可用的多模态底座只有三个**——`Qwen2.5-VL-3B`（主）、`gemma-3-4b-it`（跨家族）、`InternVL2.5-1B`（冒烟）。你点的两个都不成立：Qwen3-4B 是纯文本模型，Qwen3.5-2B 权限锁死。

**规模轴怎么办**：训练臂全部 ≤5B，但"更大模型"这条基线不能省——用 **9B 与 27B 的 4 bit 推理**补两个点（只推理，不训练，各 ~1.5 节点·h）。这样"扩容 vs 分配算力"的对比仍然成立。

底座口径：论文写 `Qwen2.5-VL-3B`（主）+ `gemma-3-4b`（跨家族），9B/27B 只作推理规模点。不要写 `Qwen3.5-VL`——不存在。

---

## 2 · 数据：本地为零，全部要下载

### 2.1 本地有什么

```
/ssd/common/datasets/  → medical-image-analysis, pose-analysis
/hdd/common/datasets/  → computer-vision, medical-image-analysis, open-source-EMEG-datasets
```
**没有一个能用于多模态决策。** 也没有 JevBench、Mind2Web、WebArena 的本地副本。

### 2.2 网络可用（已验证）

`curl https://huggingface.co` → HTTP/2 200；pypi 200。下表是我逐个 HEAD 探测过的：

| 数据集 | HF repo | 状态 | 规模 | 用途 |
|---|---|---|---|---|
| MMMU | `lmms-lab/MMMU` | ✅ 200 | ~1.2 GB 图 | 评测主集（900 题，4 选项） |
| ScienceQA | `derek-thomas/ScienceQA` | ✅ 200 | ~0.6 GB | 训练 + 评测（图表/示意图） |
| AI2D | `lmms-lab/ai2d` | ✅ 200 | ~0.5 GB | 训练 + 评测（科学示意图） |
| ChartQA | `lmms-lab/ChartQA` | ✅ 200 | ~0.4 GB | 训练 + 评测（图表，**候选比较主战场**） |
| **MMLU** | `cais/mmlu` | ✅ 200 | ~0.16 GB | **文本层锚点**：低 P/D 极端，训练 10k + 评测 1500 |
| TextVQA | `lmms-lab/TextVQA` | ✅ 200 | ~5 GB（COCO） | 训练（照片，需转 MCQ，取 6k 子集） |
| DocVQA | `lmms-lab/DocVQA` | ✅ 200 | ~2 GB | 训练（文档，需转 MCQ，取 4k 子集） |
| MMBench | `lmms-lab/MMBench` | ✅ 200 | ~1 GB | 补充评测（英文/中文 MCQ） |
| Mind2Web | `osunlp/Mind2Web` | ✅ 200 | ~10 GB+（截图） | **可选**：网页决策层，需存储批准 |
| MMVP | `lmms-lab/MMVP` | ❌ 401（gated） | 小 | 放弃——反事实自建更好 |
| BLINK | `lmms-lab/BLINK` | ❌ 401（gated） | — | 放弃 |

### 2.3 体积预算（决定能不能在 4.7 GB 里活）

| 方案 | 原始 | 下载耗时（128 KB/s） | 取舍 |
|---|---|---|---|
| **四件套**：MMLU + ChartQA + AI2D + ScienceQA | ~1.66 GB | **~3.6 h** | ✅ 必下，一夜完成 |
| + MMMU | +1.2 GB | +2.6 h | ⏳ 第二波，视实测带宽 |
| + TextVQA 6k | +5 GB | +11 h | ❌ 放弃（带宽） |
| + DocVQA 4k | +2 GB | +4.4 h | ❌ 放弃（带宽） |
| + Mind2Web 1k | +10 GB | +22 h | ❌ 本期放弃（且需 22 h 纯等） |

**因为没有截图层，论文定位只能是"多模态判断题的算力分配"，不能叫"决策模型"。** 这条写进 limitation，别在标题里暗示 Agent 场景。

**建议**：图放 `/ssd/yanjc/Data/awlt/images`，workspace 只留 JSONL（<100 MB）。`HF_HOME` 必须指到 `/ssd/yanjc/hf_cache`，否则默认 `~/.cache/huggingface` 会瞬间写满 `/home`（4.7 GB）。

---

## 3 · 数据流水线（4 步，每步都有验收）

### 3.1 统一 schema

```json
{"id":"sqa-train-000123","dataset":"scienceqa","split":"train",
 "question":"...","options":[{"label":"A","text":"..."},...],
 "image":"images/scienceqa/123.png","answer":"B",
 "meta":{"modality":"diagram","n_options":4,"source_id":"..."}}
```

约束：候选 2–24；`answer` 必在选项内；图像路径相对于数据根；`modality ∈ {chart, diagram, photo, document, screenshot}`。

### 3.2 MCQ 转换（TextVQA / DocVQA 必需）

自由问答转多选：正确答案 + 从**同数据集其他题答案**采样 3 个干扰项，去重、去近义（编辑距离 >3）、随机打乱，保证 4 选项。**验收**：随机抽 100 条人工/教师复核，干扰项不出现"语义上也对"的情况。

### 3.3 去重与污染控制

- MinHash（Jaccard>0.8）+ 图像感知哈希（pHash 汉明距 <5）双去重。
- 训练/评测隔离：同一 dataset 的 train/test 原样分开，不跨集合并。
- 污染抽检：对评测集每题生成 2 个 paraphrase，原题 vs 变体准确率落差 >8pp 的移出主表。

### 3.4 反事实视觉子集（替代 gated 的 MMVP）

对评测集每题的图像做三种替换：**空白灰图**、**同数据集随机他图**、**中心裁剪 30%**。用 base 模型跑：

> 原图对 且 灰图错 → 记为 visual-necessary

预期产出 400–700 条。这是"视觉必要性"的唯一干净来源（同模型、同 prompt、只动图），比跨模型筛选可靠。

### 3.5 分层标签

| 分层 | 来源 | 用途 |
|---|---|---|
| 候选数 | `n_options` | 推论 1 的自变量 |
| 候选相似度 | base 模型 t=1 的 margin / entropy | 推论 1 的主自变量 |
| 组合深度 `t*` | S1 模型强制停步扫描（首次答对的最小步数） | 推论 1 的第二自变量 |
| 模态 | dataset → modality 映射 | 推论 2 的分层 |
| P/D | E0 实测每样本 prefill/decode 耗时 | 推论 2 的自变量 |

---

## 4 · 8 个 (K,R) 配置的具体实参

### 4.1 成本模型（本计划的核心修正）

实测前用这个式子做预算，E0 之后替换：

```
L(K,R) = P + (R−1)·max(K·c_pos, B) + O
```

**[2026-11-23 实测，Qwen2.5-VL-3B，4090，seq=1111（494 图 token + 617 文本）]**

| 量 | 实测 | 备注 |
|---|---|---|
| P（prefill） | **190 ms** | 其中视觉塔占 **132 ms（69%）** |
| D（单步 decode） | **50 ms** | 含 harness 开销，vLLM 下会更低 |
| V（视觉塔） | 132 ms | 只跑一次，与思考步数无关 |
| n=2 / n=4 | 240 / 341 ms | **1.26× / 1.79×** |
| 峰值显存 | 7.6 GiB | 3B bf16 |

短 prompt（53 token）对照：P=37 ms、D=36 ms → n=4 要 **3.9×**。所以倍数强烈依赖图 token 数：
**图越重，思考越便宜**（与推论 2 同向）。

按公式 `L = P + (R−1)·max(K·c_pos, B)`：`B ≈ 50 ms`（实测的 D），`K·c_pos` 在 K≤8 时约 2.4 ms，
所以**宽度仍免费、每轮仍 ≈50 ms**，但 P 被视觉塔抬高后，1.79× 而不是先前估的 1.19×。

这条式子把设计原则说死了：**能塞进 K 的都塞进 K，R 要省着用**。所以网格的重心是"大 K、小 R"，而 `R>1` 是否值得，正是科学问题。

### 4.2 配置表（3B 网格）

| ID | K | R | 训练配置 | 显存 | 单次时长 |
|---|---|---|---|---|---|
| G0 | 0 | 1 | 纯 SFT，无槽位 | ~9 GB | 2.5 h |
| G1 | 1 | 2 | 单槽 + 1 轮迭代（≈ 深度臂 n=2） | ~10 GB | 3 h |
| G2 | 1 | 4 | 单槽 + 3 轮（深度臂 n=4） | ~10 GB | 3.5 h |
| G3 | 2 | 1 | 2 槽单次 | ~10 GB | 3 h |
| G4 | 4 | 1 | 4 槽单次 | ~11 GB | 3 h |
| G5 | 8 | 1 | 8 槽单次 | ~11 GB | 3.2 h |
| G6 | 4 | 2 | 4 槽 + 1 轮精炼 | ~11 GB | 4 h |
| G7 | 8 | 2 | 8 槽 + 1 轮精炼 | ~12 GB | 4.5 h |

统一：Qwen2.5-VL-3B，LoRA r=16（q/k/v/o + MLP），lr 1e-4 cosine，batch 1 × 8 卡 DDP，grad ckpt，图像长边 ≤768、≤512 图 token，序列 ≤1200，2 epoch。

### 4.3 4B 跨家族确认组

`gemma-3-4b-it`，只跑 G2（深度极）、G5（宽度极）、G7（并行精炼）三个点。配置同上但 seq ≤1200、显存约 13 GB、单次 ~3.5 h。

### 4.3b 推理规模点（不训练）

`Qwen3.5-9B` 4bit、`Qwen3.8-27B` 4bit，在 3000 题评测集上各跑一遍，作为"扩容能买到多少精度"的参照。只推理，各 ~1.5 节点·h。

### 4.4 总量

| 项 | 节点·h |
|---|---|
| 3B 网格 8 配置 | 25 |
| 4B（gemma）确认 3 配置 | 11 |
| 9B / 27B 4bit 推理规模点 | 3 |
| 评测（3000 题 × 11 配置 × 3 种子） | 9 |
| 对照臂（CVRR 式 / ParaThinker 式 / PCCoT 式 / 采样 / 阶梯） | 18 |
| 消融（α 门控、query 源、R 细分） | 12 |
| 数据下载与转换（CPU，不占卡） | 0 |
| 余量 | 15 |
| **合计** | **~90 节点·h**（上限 120） |

---

## 5 · 评测与统计

- 主判据集 **3000 题**：MMMU-val 900 + ChartQA-test 700 + AI2D-test 700 + ScienceQA-test 700（抽样、固定种子）。
- 4 个模态分层各 ≥400；visual-necessary 子集 400–700 单列。
- 3 种子；配对 McNemar + 10k bootstrap；MDE ≈1.1pp（3000 题）。
- 吞吐：batch 1/8/32，报 samples/s；AWLT 式逐样本步数会破坏 batch，PPLT 式单次前向不会——这条要单独测。
- 主图：**(K,R) 平面上的精度热图 + 等延迟曲线**，比单条 Pareto 更能回答问题。

---

## 6 · 12 周排期

| 周 | 内容 | 产出/闸门 |
|---|---|---|
| W0（半天） | 带宽探针（20 MB）；确认 `/ssd/yanjc` 可写与 8 卡节点；`.bashrc` 配 `HF_ENDPOINT`/`HF_HOME` | 实测速率 ≥80 KB/s |
| W1 | `nohup` 后台下四件套（3.6 h）；转统一 JSONL；去重 | `data/mcq_v1/` + 体积报表 |
| W2 | 去重/污染抽检；反事实子集；基线 SFT（G0） | **G0 过：基线精度可用** |
| W3 | G1–G3（深度侧） | 曲线：Acc vs R |
| W4 | G4–G5（宽度侧） | 曲线：Acc vs K |
| W5 | G6–G7（并行精炼）+ gemma-4B 三点 | **H1：等 FLOPs 主表** |
| W6 | 分层：候选相似度 × t\\* 交互 | **H2（推论 1）** |
| W7 | P/D 实测回归 + 最优 (K,R) 随 P/D 移动 | **H3（推论 2）** |
| W8 | 吞吐与批处理（含 vLLM 试验） | **H4** |
| W9 | 三组必跑对照（CVRR 式 / ParaThinker 式 / PCCoT 式） | **H5** |
| W10 | α 门控 + query 源 A/B（降级为分析） | — |
| W11 | 写作 | 图 1–4 |
| W12 | 开源：扫描脚本 + 3000 题集 + 反事实子集 | repo |

---

## 7 · 降级路径（若存储只能给 4.7 GB）

| 降级 | 做法 | 代价 |
|---|---|---|
| D1 | 只留 ScienceQA + AI2D + ChartQA（压缩后 ~1.3 GB），训练 20k、评测 1800 | MDE 升到 ~1.4pp；模态只剩 chart/diagram，**照片与文档层消失** |
| D2 | 不做 7B 确认，只跑 3B | 结论的规模外推变弱，但 (K,R) 相对结论仍成立 |
| D3 | 不做 G7（8 槽 + 2 轮） | 失去"并行精炼"这一格，主战场退化为"宽度 vs 深度" |
| D4 | 放弃 Mind2Web 截图层 | 与 JEV 真实场景的距离变远，论文只能讲"多模态判断题" |

**D1 + D4 同时发生时，建议不写论文，先写技术报告**：没有截图层的"决策模型"故事，审稿人会一直问"这和 MMMU 上多选有什么区别"。

---

## 8 · 风险

| 风险 | 触发 | 应对 |
|---|---|---|
| 存储拿不到 | W1 结束仍只有 4.7 GB | 走 D1，并把论文范围收窄到图表/示意图 |
| 下载被限速/断 | 单集 >2 h 未完成 | 改用 `hf_transfer` 或 `--max-workers`；优先 ChartQA/AI2D（小） |
| 槽位学成 no-op | K 扫描全平 | 已知风险（filler tokens 结论）；先看 `K=0 vs K=8` 的 loss 曲线，若无差异即转为负结果论文 |
| 3B 与 7B 结论不一致 | 7B 三点不跟随 3B 趋势 | 以 7B 为准，3B 降级为"消融平台"，并把这个不一致写进 limitation |
| 反事实子集太小 | <200 条 | 扩大候选池到训练集，只借其图像做反事实（不进训练） |
| 评测污染 | paraphrase 落差 >8pp | 该题移出主表，重算 H1 |

---

## 附 · W1 的可执行命令（待存储批准后跑）

```bash
# 先在你的登录 shell 里跑（我的 shell 对 /ssd 是只读）
export DATA=/ssd/yanjc/Data/awlt
export HF_HOME=$DATA/hf_cache
export HF_ENDPOINT=https://hf-mirror.com
export http_proxy=http://10.0.0.204:1080 https_proxy=http://10.0.0.204:1080
mkdir -p $DATA/{raw,images,jsonl} $HF_HOME /hdd/yanjc/awlt_backup

# 只下 4 个必选集，先不碰 TextVQA/DocVQA
# 用 CLI 而不是 snapshot_download：CLI 支持断点续传，1 Mbps 下断一次能接着下
nohup bash -c '
  hf download cais/mmlu --repo-type dataset --local-dir $DATA/raw/mmlu
  hf download lmms-lab/ChartQA --repo-type dataset --local-dir $DATA/raw/chartqa
  hf download lmms-lab/ai2d --repo-type dataset --local-dir $DATA/raw/ai2d
  hf download derek-thomas/ScienceQA --repo-type dataset --local-dir $DATA/raw/scienceqa
' > $DATA/download.log 2>&1 &

tail -f $DATA/download.log     # 挂 tmux 里看进度
```

验收：`du -sh $DATA/raw/*` 与 §2.3 的预算偏差 <30%；`df -h $DATA` 余量 >400 GB。
