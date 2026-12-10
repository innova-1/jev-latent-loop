"""evalkit.adapters.readings —— "答案怎么取"这一步。

两种读法，输入完全相同（一批 (Sample, PromptParts, 图片)），输出统一为 Prediction：

    logits_letter   前向一次，取最后一个位置的字母 logits，argmax
                    · 分数 = 每个字母所有单 token 形式的 logsumexp
                    · 概率 = 在本题有效选项内 softmax
                    · 不生成、不受解码参数影响
    generate        正常生成若干 token，再用 scoring 步骤解析出字母
                    · 用于复现官方生成式口径 / 检查截断损失

新增读法：继承 Reading，实现 run()，@register("reading", "name")。
"""
from __future__ import annotations

from typing import Any

import torch

from ..registry import register
from ..types import Prediction, PromptParts, Sample

Batch = list[tuple[Sample, PromptParts, list]]   # (样本, 题面, PIL 图片列表)


def _device(model):
    return next(model.parameters()).device


class Reading:
    """读法基类。run() 是唯一入口。"""

    name = "base"

    def run(self, *, model, processor, adapter, scorer, batches, cfg) -> list[Prediction]:
        raise NotImplementedError


@register("reading", "logits_letter")
class LogitsLetterReading(Reading):
    """答案位置 logits 读法（决策式）。与旧 eval/eval_logits.py 逐字段兼容。"""

    name = "logits_letter"

    def run(self, *, model, processor, adapter, scorer, batches, cfg) -> list[Prediction]:
        device = _device(model)
        tokenizer = processor.tokenizer
        form_cache: dict[tuple[str, ...], dict[str, list[int]]] = {}
        out: list[Prediction] = []

        for bi, batch in enumerate(batches):
            texts = [parts.text for _, parts, _ in batch]
            images = [img for _, _, imgs in batch for img in imgs]   # 多图按题内顺序展平
            inputs = adapter.prepare_inputs(processor, texts, images)
            inputs = adapter.move(inputs, device)
            with torch.inference_mode():
                logits = adapter.forward_logits(model, inputs)
            logp = torch.log_softmax(logits.float(), dim=-1).cpu()

            for (sample, parts, _), lp in zip(batch, logp):
                key = tuple(sample.labels)
                if key not in form_cache:
                    form_cache[key] = adapter.letter_forms(tokenizer, sample.labels)
                forms = form_cache[key]

                scores = {
                    label: torch.logsumexp(lp[ids], 0).item()
                    for label, ids in forms.items() if ids
                }
                z = torch.tensor(list(scores.values()))
                probs = torch.softmax(z, 0).tolist() if z.numel() else []
                pred = max(scores, key=scores.get) if scores else None
                order = sorted(probs, reverse=True)
                out.append(Prediction(
                    id=sample.id,
                    pred=pred,
                    gold=sample.answer,
                    ok=(pred == sample.answer),
                    scores=dict(zip(scores, probs)),
                    extra={
                        "subject": sample.meta.get("subject"),
                        "margin": round(order[0] - (order[1] if len(order) > 1 else 0.0), 4),
                        "letter_mass": round(float(torch.logsumexp(z, 0).exp()) if z.numel() else 0.0, 4),
                    },
                ))
            if bi % 10 == 0:
                done = len(out)
                print(f"[{done}/{sum(len(b) for b in batches)}] "
                      f"acc={sum(p.ok for p in out)/done:.4f}", flush=True)
        return out


@register("reading", "generate")
class GenerateReading(Reading):
    """生成式读法：生成 → 由 scoring 步骤解析字母。"""

    name = "generate"

    def run(self, *, model, processor, adapter, scorer, batches, cfg) -> list[Prediction]:
        device = _device(model)
        out: list[Prediction] = []
        for bi, batch in enumerate(batches):
            texts = [parts.text for _, parts, _ in batch]
            images = [img for _, _, imgs in batch for img in imgs]
            inputs = adapter.prepare_inputs(processor, texts, images)
            inputs = adapter.move(inputs, device)
            texts_out = adapter.generate(
                model, processor, inputs,
                max_new_tokens=cfg["max_new_tokens"], greedy=cfg["greedy"],
            )
            for (sample, _, _), text in zip(batch, texts_out):
                pred = scorer.parse(text, sample.labels, sample=sample)
                out.append(Prediction(
                    id=sample.id, pred=pred, gold=sample.answer, ok=(pred == sample.answer),
                    text=text, extra={"subject": sample.meta.get("subject")},
                ))
            if bi % 10 == 0:
                done = len(out)
                print(f"[{done}/{sum(len(b) for b in batches)}] "
                      f"acc={sum(p.ok for p in out)/done:.4f}", flush=True)
        return out
