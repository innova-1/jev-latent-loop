"""evalkit.extensions._template —— 四步的扩展样板。本文件不会被自动导入。

要新增一步实现时，把对应样板复制到别处（或取消本文件的注释），改两处即可：

    1. 类里填具体逻辑
    2. CONFIG 里把该步骤的 adapter 改成注册名

规则（三条，足以保证与流水线兼容）：
    dataset → 返回 list[Sample]
    model   → 只覆盖需要的钩子，其余继承 HfVlAdapter
    reading → run(...) 返回 list[Prediction]
    scoring → parse() 解析自由文本，score() 判对错

不要往这三种数据结构之外传状态；需要额外信息就塞进 Sample.meta / Prediction.extra。
"""
from __future__ import annotations

# 取消注释即启用（注意：注册名不能与内置实现重名）
#
# from ..registry import register
# from ..types import Option, Prediction, Sample
# from ..adapters.datasets import DatasetAdapter, record_to_sample
# from ..adapters.models import HfVlAdapter
# from ..adapters.readings import Reading
# from ..adapters.scorings import Scorer
#
#
# # ---------------- 1. 数据集 ----------------
# # 场景：官方 MMMU parquet 目录（每学科一个 validation-*.parquet，含 image_1..image_7）
# @register("dataset", "mmmu_parquet")
# class MMMUParquetAdapter(DatasetAdapter):
#     name = "mmmu_parquet"
#
#     def load(self, cfg):
#         import glob, os
#         import pandas as pd
#         from ...paths import RAW
#
#         files = glob.glob(str(RAW / "mmmu_official" / "*" / "validation-*.parquet"))
#         samples = []
#         for f in files:
#             subject = os.path.basename(os.path.dirname(f))
#             df = pd.read_parquet(f)
#             df = df[df["question_type"] == "multiple-choice"]
#             for _, row in df.iterrows():
#                 images = [f"images/mmmu_official/{row['id']}-{i}.png"
#                           for i in range(1, 8) if row.get(f"image_{i}") is not None]
#                 samples.append(Sample(
#                     id=row["id"], question=row["question"],
#                     options=[Option(label=chr(65 + i), text=str(t))
#                              for i, t in enumerate(row["options"])],
#                     answer=row["answer"], images=images, meta={"subject": subject},
#                 ))
#         return samples
#
#
# # ---------------- 2. 模型 ----------------
# # 场景：某模型的字母 token 会被切成两个 token，需要换判定方式
# @register("model", "my_vl")
# class MyVlAdapter(HfVlAdapter):
#     name = "my_vl"
#
#     def letter_forms(self, tokenizer, labels):
#         forms = {}
#         for label in labels:
#             ids = tokenizer.encode(" " + label, add_special_tokens=False)
#             forms[label] = ids          # 多 token 时这里改成"首 token + 约束"，或换读法
#         return forms
#
#     def prepare_inputs(self, processor, texts, images):
#         # 该模型要求图像先缩到固定尺寸、或文本里用 <image> 而不是 {"type": "image"}
#         inputs = processor(text=texts, images=images or None, return_tensors="pt", padding=True)
#         return inputs
#
#
# # ---------------- 3. 读法 ----------------
# # 场景：读 "Answer:" 之后第一个 token 的概率分布，但不做 logsumexp
# @register("reading", "first_token")
# class FirstTokenReading(Reading):
#     name = "first_token"
#
#     def run(self, *, model, processor, adapter, scorer, batches, cfg):
#         out = []
#         for batch in batches:
#             texts = [p.text for _, p, _ in batch]
#             images = [im for _, _, imgs in batch for im in imgs]
#             inputs = adapter.move(adapter.prepare_inputs(processor, texts, images),
#                                   next(model.parameters()).device)
#             logits = adapter.forward_logits(model, inputs)
#             for (sample, _, _), row in zip(batch, logits):
#                 pred = sample.labels[int(row.argmax())]
#                 out.append(Prediction(id=sample.id, pred=pred, gold=sample.answer,
#                                       ok=False))
#         return out
#
#
# # ---------------- 4. 判定 ----------------
# # 场景：数据集 gold 是文字而不是字母，需要按选项文字匹配
# @register("scoring", "text_match")
# class TextMatchScorer(Scorer):
#     name = "text_match"
#
#     def score(self, pred, gold):
#         return pred is not None and gold is not None and pred.strip().lower() == gold.strip().lower()
