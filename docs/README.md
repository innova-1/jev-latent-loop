# 文档地图

> v1 · 2026-11-24 · 状态：生效 · 取代 README.md 里的旧文档地图
>
> 原则：**一个事实一个家**。项目状态只在 `../AGENTS.md §6`；结果只在登记表 `registry.jsonl` 与阶段文档；其余文档引用不复制。过期文档移入 `archive/` 并留指针；ADR 只追加不改号。

## 阅读顺序
`../CLAUDE.md`（入口与 /ssd 清单）→ `../AGENTS.md`（协议与状态）→ 本页 → 当前阶段文档。

## 执行层（当前主线）
| 文档 | 作用 | 状态 |
|---|---|---|
| [`stage1-baseline.md`](stage1-baseline.md) | 阶段 1：评测基线协议与结果表（B1–B6、延迟） | 骨架，待填 |
| [`stage2-jev-baseline.md`](stage2-jev-baseline.md) | 阶段 2：经典 JEV 式 LoRA SFT（E1）协议与结果 | 骨架，待填 |
| [`stage3-pplt-awlt.md`](stage3-pplt-awlt.md) | 阶段 3：PPLT / AWLT / (K,R) 对照协议与结果 | 骨架，待填 |
| [`runs/`](runs/) | 每个训练/评测一张 run card（模板 `runs/_TEMPLATE.md`） | 随 run 增加 |
| `/ssd/yanjc/results/awlt/registry.jsonl` | 机器可读结果登记表（`jev.tracking.append_registry`） | 尚未创建 |
| [`paper-plan.md`](paper-plan.md) | **论文与毕设总计划**：假设与判据、数据与功效、实验清单、排期、投递（2026-12-01） | Proposed，待用户确认 §9 |
| [`research-plan.md`](research-plan.md) | 资源盘点与总计划（v1 草案，已被执行计划细化） | 生效（总览） |

## 决策与背景
| 文档 | 作用 | 状态 |
|---|---|---|
| [`decisions.md`](decisions.md) | ADR-001~040；035–040 为 Proposed（待用户确认） | 生效 |
| [`lit-review.md`](lit-review.md)、[`portfolio.md`](portfolio.md) | 文献复查；(K,R) 设计空间与取舍 | 生效 |
| [`tech-plan.md`](tech-plan.md)、[`experiment-plan.md`](experiment-plan.md)、[`prereg.md`](prereg.md) | AWLT 深度臂设计、H1–H7、预注册阈值（按 7B 写，2–3B 需重新校准并重冻结） | 部分过期 |
| [`e1-e3-plan.md`](e1-e3-plan.md) | 基于 Qwen3-VL-2B 的 E1/E3 方案 | **被 stage2/stage3 取代**（保留作背景） |
| [`experiment-roadmap.md`](experiment-roadmap.md) | E0–E4 路线（底座写 Qwen2.5-VL-3B，与 E0 实际不符） | 过期，待移入 `archive/` |
| [`impl-plan.md`](impl-plan.md)、[`cluster.md`](cluster.md)、[`env-inventory.md`](env-inventory.md) | 实施规划、集群与环境清单 | 背景；其中版本号以 CLAUDE.md 清单为准 |
| `*-proposal.html`、`ltd-report.html`、`feasibility-report.html` | 提案原文与历史报告 | 背景（其中延迟数字已被 ADR-014/021/024 修正） |
| [`archive/`](archive/) | 历史版本 | 历史 |

## 命名与模板
- run_id：`{阶段}-{底座}-{变体}-s{种子}`；底座缩写：`q25vl3b`=Qwen2.5-VL-3B-Instruct，`q3vl2b`=Qwen3-VL-2B-Instruct，`g3-4b`=gemma-3-4b-it。
- 每份文档头：`版本 · 日期 · 状态 · 取代/被取代`。
