# 阶段 2 · 经典 JEV 式基线（E1）

> v0 · 2026-11-24 · 状态：骨架 · 计划出处：执行计划 §6 · 前置：阶段 1 达标

**定义**：单次前向；答案位置对 `ĠA…ĠX` 做 CE；LoRA r=16（q/k/v/o + gate/up/down）；不生成、不引控制 token。对 JEV 思路的自实现，**不是官方 JEV 数字**。

## 前置检查
1. `train/train.py --limit 64` profile collate/前向/反向（旧实测 ≈100 s/步，原因未验证）。
2. 20 步冒烟：loss 下降、显存、`--resume` 可续。
3. `pytest tests/` 通过。

## 协议
- 数据：默认 `train_mmmu_test.jsonl`（9,511）；追加 `train.jsonl` 子集须用户确认。
- 起点超参：lr 1e-4 cosine，warmup 5%，2 epoch；先 1 个种子，通过后补到 3 个。
- 评测：同一 checkpoint 做 B2 口径（logits）与 B1 口径（生成式）。
- 判据：logits 较 B2 提升 ≥ +3pp 且生成式同向；3 种子均值±std；<3pp 不下结论。提升只出现在被截断子集则判为格式收益。

## 结果表
| run_id | 种子 | logits acc | 生成式 acc | 较 B2 差（CI） | McNemar p |
|---|---|---|---|---|---|
| （待填） | | | | | |
