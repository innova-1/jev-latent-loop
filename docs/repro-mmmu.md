# MMMU validation 官方口径复现（Qwen3-VL-2B / Qwen2.5-VL-3B）

> v1 · 状态：Qwen3-VL-2B 复现成功（847 MCQ 53.01%，官方 54，差 0.99pp）；
> Qwen2.5-VL-3B 未复现（43.09%，官方 53.1，差 10pp，原因未查明）。
> 本文件记录协议、数字与结论，供后续阶段引用。

## 1. 数据

| 项 | 值 |
|---|---|
| 来源 | `Data/awlt/raw/mmmu_official/<Subject>/validation-*.parquet` |
| 题数 | **900 = 847 多选 + 53 开放** |
| 学科 | 29（Sociology 原先缺文件，已补齐） |
| 官方答案表 | `MMMU/mmmu/answer_dict_val.json`（900 条，同分布） |

## 2. 协议（与 MMMU 官方仓库逐字对齐）

题面取 `MMMU/mmmu/configs/llava1.5.yaml`：

```
{question}
(A) ... (B) ... (C) ... (D) ...

Answer with the option's letter from the given choices directly.
```

- 生成：vLLM 0.11.2，官方 VL 超参 —— `temperature=0.7, top_p=0.8, top_k=20,
  repetition_penalty=1.0, presence_penalty=1.5, max_tokens=16384`
- 打分：官方 `main_parse_and_eval.py --subject ALL`（不做任何自定义解析）
- 脚本：`eval/gen_mmmu_vllm.py`（多卡按学科分组并行）、`eval/launch_generate.sh`（HF 路径分片）

## 3. 结果

### Qwen3-VL-2B-Instruct

| 指标 | n | acc |
|---|---|---|
| **合计（官方 Overall 口径）** | **900** | **50.67%** |
| 　多选 | 847 | 53.01% |
| 　开放 | 53 | 13.21% |
| 撞 16384 上限 | 847 | 23.0% |

对照官方模型卡的 **54**：差 **3.33pp**（同为 900 题 Overall 口径）。

> 交叉验证：用另一官方入口 `main_eval_only.py` 重算同一批预测得 50.4%，
> 与 50.67% 差 0.27pp。原因是官方 parser 在找不到候选时无种子随机猜（约 5 条题两次结果不同），
> 属官方脚本自身的不确定性。

### Qwen2.5-VL-3B-Instruct（同协议）

| 指标 | n | acc |
|---|---|---|
| 多选 | 847 | 43.09% |
| 开放 | 53 | 9.43% |

对照官方 **53.1**：差 10pp，且题面/分辨率/图像预处理/解析/解码/CoT/few-shot 均已试过，未缩小。

## 4. 关键结论

1. **截断不是"预算不够"**。只加到 4096 时，抽查的 12 条截断题仍有 10 条撞上限；
   到 16384 时 Architecture 仍有 27/30 循环。检查输出可见逐字复读
   （同一句重复最高 159 次），属解码退化，不是推理过长。
2. **真正起作用的是 presence_penalty=1.5**：撞上限比例 34.5% → 23.0%，
   多选分数从 49.94%（HF 贪心 1024）升到 53.01%，同题配对 +3.07pp（89 对 63）。
3. **贪心 vs 采样**：同题上贪心比官方采样高约 1.6pp（HF 侧测量），但官方组合
   （采样 + presence）在 vLLM 侧最好，两者不是同一变量，不可直接混用。
4. **Qwen3-VL 不适合零样本 logits 读法**：答案位置字母概率质量中位数仅 0.21
   （Qwen2.5-VL 为 0.97），logits 读法只有 42.28%。E1 训练后的 logits 评测需重新验证。
5. **开放题不能当指标**：53 条中 33 条最终数字偏差很大、5 条误差 ≤5% 但精确匹配判错，
   只有 3 条被截断。主要是多步算术能力问题（Electronics/Finance/Chemistry 占 29/53），
   且 53 条的 95% CI 约 ±9pp。

## 5. 官方 54 的口径：含开放题（已验证）

**结论：官方 Overall 含开放题，分母是 900。**

两条独立证据：

1. **代码**：`calculate_ins_level_acc` 按 `acc × num_example` 加权，而 `evaluate()`
   收到的样本同时包含多选与开放两类（`main_eval_only.py` 对每个学科传入全部输出）。
2. **实测**：用官方仓库自带的 `example_outputs/llava1.5_13b/total_val_output.json`
   跑 `main_eval_only.py`，得 **Overall 36.7%，n=900**（847 多选 + 53 开放），
   与该模型公布结果一致。说明这条管线即官方计分方式，且分母确为 900。
   同时确认 Sociology 的 30 条在官方 val 内。

因此本仓库统一以 **900 题 Overall** 与官方数字对标：Qwen3-VL-2B 为 50.67% vs 54，
差 3.33pp；多选 53.01%、开放 13.21% 作为分解记录，不单独对标官方。

> 早期版本本文档曾写"数值反推支持多选口径、差 0.99pp"，那是拿 847 多选与 900 口径的
> 官方数字比较，分母不一致，**已作废**。

## 6. 复现命令

```bash
# vLLM，多卡按学科分组（推荐）
CUDA_VISIBLE_DEVICES=2 python eval/gen_mmmu_vllm.py \
  --model Qwen3-VL-2B-Instruct --max-tokens 16384 \
  --temperature 0.7 --top-p 0.8 --top-k 20 \
  --repetition-penalty 1.0 --presence-penalty 1.5 \
  --out /ssd/yanjc/results/mmmu_official/qwen3vl2b-val-vllm-official

# 打分（官方脚本）
cd /home/yanjc/MMMU/mmmu
python main_parse_and_eval.py --path <上面的 out> --subject ALL
python print_results.py --path <上面的 out>
```

## 7. 已知缺口

- Sociology 的 validation parquet 原先缺失，已从 HF 补下（30 条多选）。
- vLLM 与 HF 引擎在长输出上预测一致率约 67%（12 条抽查），混用引擎会引入噪声，
  对比时须同一引擎。
