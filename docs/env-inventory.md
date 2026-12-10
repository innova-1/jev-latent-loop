# 环境与公共模型清单

> 探查时间 2026-11-17 · 探查范围 `/ssd/common/LLMs`、`/hdd/common/LLMs`、`/hdd/common/models`、`/mnt/nfs_share_pro`
> 结论会直接影响底座选型（ADR-012）与训练精度策略（ADR-013）。

---

## 1. 摘要

1. **报告里的底座不存在**。全盘没有 `Qwen3.5-VL-7B`。但 **`Qwen3.5-9B` 本身就是原生多模态**（`Qwen3_5ForConditionalGeneration`，27 层 ViT，hidden 1152，patch 16，out 4096），19.3 GB。`Qwen3.8-27B` 同族同架构，55.6 GB。
2. **有一个 7B VL 副本是真权重**：`Qwen2.5-VL-7B-Instruct-modelscope`，16.6 GB，5 分片完整（28 层，hidden 3584，vocab 152064，`tie_word_embeddings=False`）。
3. **同名目录 `Qwen2.5-VL-7B-Instruct` 是空壳**：5 个 `.safetensors` 全是 135 字节的 Git LFS 指针，直接加载会炸。别用。
4. **`Qwen3-VL-2B-Instruct` 没有权重**（目录 11 MB，无 safetensors），同样不可用。
5. **24 GB 卡决定了精度策略**：7B bf16 LoRA 可行（约 18–21 GB）、9B bf16 不可行（19.3 GB 权重 + 激活）、27B 只能 4 bit 推理。详见 §5。

## 2. 硬件

| 项 | 实测 |
|---|---|
| GPU | `/dev/nvidia*` 有 16 个设备节点，与"8 卡"吻合；**但本 shell 里 `nvidia-smi` 报驱动不可用**（容器未透传驱动），所以下面的估算全部是**规格推算，不是实测** |
| 型号假设 | RTX 4090 24 GB / 1008 GB/s / bf16 峰值约 165 TFLOPS / 无 NVLink、P2P 关闭 |
| CPU / 内存 | 80 vCPU / 1007 GB（足够跑 8 路 dataloader 与图像解码） |
| 存储 | `/ssd` 26 TB 可用、`/hdd` 26 TB 可用、`/mnt/nvme_share` 1 TB 可用（均 91–93% 已用，注意别占满） |

**待办**：在训练容器里跑 `nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv` 与 `nvidia-smi topo -m`，确认（a）真的是 4090 而不是 4090D/L20，（b）8 卡是否同 NUMA，（c）P2P 是否可用。这三项会改 §5 的策略。

## 3. 可用的多模态底座

| 模型 | 磁盘 | 结构 | 单卡 24 GB 训练可行性 |
|---|---|---|---|
| `Qwen2.5-VL-7B-Instruct-modelscope` | 16.6 GB | 28 层 / hidden 3584 / ViT 32 层 1280 | ✅ bf16 LoRA，seq ≤1536、batch 1（约 19–21 GB） |
| `Qwen2.5-VL-3B-Instruct` | 7.5 GB | qwen2_5_vl | ✅ 宽裕，适合冒烟与快速消融 |
| `Qwen3.5-9B` | 19.3 GB | 原生 VL，vision out 4096 | ⚠️ 仅 QLoRA（4 bit ≈5 GB）或 seq ≤1024 硬撑 |
| `Qwen3.8-27B` | 55.6 GB | 原生 VL，vision out 5120 | ❌ 训练不可行；4 bit 推理约 15 GB 可跑 |
| `gemma-3-12b-it` | 24.4 GB | gemma3 多模态 | ⚠️ QLoRA；作为第二家族对照 |
| `gemma-3-27b-it` | 54.9 GB | gemma3 | ❌ 仅 4 bit 推理（阶梯基线） |
| `Qwen2.5-Omni-7B` | 22.4 GB | 文/图/音/视频 | ⚠️ 含音频分支，对本任务过重，不选 |
| `InternVL2.5-1B` | 1.9 GB | internvl_chat | ✅ 极小，仅作管道联调 |
| `llava-llama-2-7b` / `llava-phi-3-mini` | 13.5 / 8.3 GB | llava | 备用，token 接口老，不优先 |

不可用（空壳/指针）：`Qwen2.5-VL-7B-Instruct`（LFS 指针）、`Qwen3-VL-2B-Instruct`（无权重）。

## 4. 文本与工具模型（供 baseline / 教师）

- 推理与教师模型：`QwQ-32B`、`DeepSeek-R1-Distill-Qwen-32B/14B/7B`、`Qwen3.8-27B`、`gpt-oss-120b/20b`。
- 规模阶梯（H4 的"更大底座"臂）：`Qwen2.5-3B-Instruct` → `Qwen2.5-7B-Instruct` → `Qwen3.5-9B` → `gemma-3-12b-it` → 27B（4 bit）。
- 注意：阶梯要**同族**才有可比性。建议主阶梯走 Qwen 系（3B/7B/9B），gemma 只作跨家族稳健性检查。

## 5. 选型与精度策略（已写成 ADR-012 / 013）

**主底座**：`Qwen2.5-VL-7B-Instruct-modelscope`
- 理由：真权重、7B 与报告目标一致、bf16 LoRA 在 24 GB 上能跑、HF 生态最成熟（自定义 `inputs_embeds` 回灌与 KV cache 操作风险最低）。

**同族校验**：`Qwen3.5-9B`（QLoRA 4 bit）
- 理由：这是唯一"新一代且原生多模态"的可训模型；用来回答"结论是否只对老一代成立"，也是与 JEMM 同源的叙事需要。

**冒烟与消融**：`Qwen2.5-VL-3B-Instruct`（bf16）
- 72h mini loop、消融扫描都在 3B 上做，主结论在 7B 上复现。这样单个消融点从 4 h 降到 40 min。

**训练并行策略**（ADR-013）：
- 4090 无 NVLink 且 P2P 关闭 → **禁用 TP，也尽量不用 FSDP**（每步 all-gather 14 GB 走 PCIe，实测会退化到 1 s/step 级）。
- 采用 **DDP + LoRA（或 QLoRA）**：每卡一份完整底座，只同步 LoRA 梯度（~40 M 参数，bf16 约 80 MB），PCIe 完全够用。
- 消融期改"一卡一配置"并行（8 个单卡任务同时跑），总吞吐与 DDP 相当，但一次出 8 个结果。

**精度策略**：
| 底座 | 训练精度 | 显存估算 | 备注 |
|---|---|---|---|
| Qwen2.5-VL-7B | bf16 LoRA r=16 | 19–21 GB | 主路径，seq ≤1536 |
| Qwen2.5-VL-3B | bf16 LoRA | 9–11 GB | 消融主力 |
| Qwen3.5-9B | NF4 QLoRA | 10–12 GB | 需在论文里说明量化换算子 |

## 6. 已提前验证的事实（省掉 W1 两项任务）

用各模型的 `vocab.json` 直接查（byte-level BPE，空格编码为 `Ġ`）：

| 模型 | `ĠA`…`ĠX`（24 个带前导空格的字母） | vocab |
|---|---|---|
| Qwen2.5-VL-7B-Instruct-modelscope | ✅ 全部存在且单 token | 151,643 |
| Qwen3.5-9B | ✅ | 248,044 |
| Qwen3.8-27B | ✅ | 248,044 |

也就是说"候选字母用带空格的单 token"这条前提成立，`tech-plan.md` 附录 C 的第 1 项可以划掉。仍需在真实 tokenizer 上确认的是：`add_special_tokens` 之后新 token 的 id 与 `lm_head` 维度、以及 PEFT 的 `modules_to_save` 是否真的让新行拿到梯度（需要 GPU 环境）。

## 7. 权限与落盘

- `/ssd/common/LLMs` 是 777（可写）但属公共资源，**只读使用**，不要往里面写。
- `/hdd/common/LLMs` 只读。
- 训练产物（checkpoint、LoRA、评测 json）落在 `/home/yanjc/jev-latent-loop/runs/`；单次 LoRA 约 100–200 MB，合并权重 16 GB 级，注意 26 TB 是共享的。
- 图像缓存建议放 `/mnt/nvme_share`（1 TB，IO 快），但只有 1 TB 余量，先算清楚图片总量。

---

## 8 · 路径索引（2026-11-23 复核）

### 8.1 模型

| 用途 | 绝对路径 | 体积 | 状态 |
|---|---|---|---|
| 网格主力 | `/ssd/common/LLMs/Qwen2.5-VL-3B-Instruct` | 7.5 GB | ✅ |
| 主表确认 | `/ssd/common/LLMs/Qwen2.5-VL-7B-Instruct-modelscope` | 16.6 GB | ✅ |
| 同族校验 | `/ssd/common/LLMs/Qwen3.5-9B` | 19.3 GB | ✅ 仅 QLoRA |
| 阶梯上限 | `/ssd/common/LLMs/Qwen3.8-27B` | 55.6 GB | ✅ 仅 4 bit 推理 |
| 跨家族 | `/ssd/common/LLMs/gemma-3-12b-it` | 24.4 GB | ✅ 仅 QLoRA |
| 冒烟/联调 | `/ssd/common/LLMs/Qwen2.5-VL-3B-Instruct`、`/ssd/common/LLMs/OpenGVLab-InternVL2_5-1B` | 7.5 / 1.9 GB | ✅ |
| 文本阶梯 | `/ssd/common/LLMs/Qwen3-4B`、`Qwen2.5-7B-Instruct`、`Qwen3.5-9B` | 8.0 / 15.2 / 19.3 GB | ✅ |
| 教师模型 | `/ssd/common/LLMs/QwQ-32B`、`DeepSeek-R1-Distill-Qwen-32B` | 65.5 GB ×2 | ✅ 4 bit 推理 |
| — | `/ssd/common/LLMs/Qwen2.5-VL-7B-Instruct` | 12 MB | ❌ LFS 指针 |
| — | `/ssd/common/LLMs/Qwen3-VL-2B-Instruct` | 11 MB | ❌ 无权重 |

其他模型根目录：`/hdd/common/LLMs`（仅 2 个，含 405B-FP8）、`/ssd/common/.cache`（HF 缓存副本，1.3 TB，含 gemma/chameleon/llama——**不要当权威副本用**）、`/hdd/common/models/huggingface`（CLIP/DINOv2 等视觉骨干，本任务不需要）。

### 8.2 数据集（本地可用性）

| 位置 | 内容 | 是否可用于本任务 |
|---|---|---|
| `/ssd/common/datasets` | `medical-image-analysis`、`pose-analysis` | ❌ |
| `/hdd/common/datasets` | `computer-vision`、`medical-image-analysis`、`open-source-EMEG-datasets` | ❌ |
| `/hdd/common/fragformer_data` | 分子数据 | ❌ |
| `/mnt/nfs_share/common/XGJ_MRI_DATA` | MRI | ❌ |
| `/mnt/nfs_share_pro/common` | `medical-image-analysis`、`sport-analysis` | ❌ |
| `/mnt/nvme_share/common/datasets` | `eICU-CRD`、`mimic-iv`（医学） | ❌ |
| `/mnt/nvme_share/common/{LLMs,hf_models}` | HuatuoGPT-o1-72B、II-Medical-8B、Medgemma-4b-it、Qwen3.8-27B-FP8；bert-base、PMC_LLaMA_7B | ❌（医学向） |

**结论：本地没有任何多模态决策数据集，也没有 MMLU 类基准**（`find` 扫到 depth 4，`/mnt/nvme_share/common/datasets` 只有 eICU 与 mimic-iv）。 需从 HF 下载（仓库与体积见 [`impl-plan.md`](impl-plan.md) §2）。

### 8.3 可写位置

| 路径 | 容量 | 我的 shell 里 |
|---|---|---|
| `/home/yanjc/jev-latent-loop`（workspace） | **4.7 GB 可用（/home 100% 满）** | 可写 |
| `/mnt/nvme_share/yanjc` | 472 GB 可用（NVMe） | 只读（需授权） |
| `/hdd/yanjc` | 26 TB 可用（机械） | 只读（需授权） |
| `/ssd/yanjc` | 26 TB 共享 | 只读（需授权） |

### 8.4 目标布局

```
/mnt/nvme_share/yanjc/awlt/        # 数据 + checkpoint + HF cache
  raw/{MMMU,ScienceQA,ai2d,ChartQA,...}/
  images/{mmmu,sqa,ai2d,chartqa}/  # 768px 压缩后
  jsonl/{train.jsonl,eval3000.jsonl,visual_necessary.jsonl}
  hf_cache/
  ckpt/{G0..G7}/
/home/yanjc/jev-latent-loop/       # 代码 + LoRA(<200MB/个) + results/*.json
```
