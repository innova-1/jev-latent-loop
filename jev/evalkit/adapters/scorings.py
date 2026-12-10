"""evalkit.adapters.scorings —— 判定这一步：把 pred 与 gold 比成 bool，必要时解析自由文本。

    letter_match   pred 与 gold 严格相等（logits 读法用，pred 已是字母）
    regex_letter   从自由文本里抽最后一个合法字母（生成式读法默认）
    official       MMMU 官方解析，找不到候选时按题 id 确定性兜底

新增判定：继承 Scorer，实现 score()（解析自由文本时才需实现 parse()）。
"""
from __future__ import annotations

import re

from ...official_parse import parse_multi_choice_official
from ..registry import register
from ..types import Sample

PATTERNS = [
    re.compile(r"(?:answer|option)\s*(?:is|:)\s*\(?\b([A-J])\b\)?", re.I),
    re.compile(r"correct\s+(?:answer|option)\s*(?:is|:)?\s*\(?\b([A-J])\b\)?", re.I),
    re.compile(r"答案\s*(?:是|为|:)?\s*\(?\b([A-J])\b\)?"),
    re.compile(r"^\s*\(?([A-J])\)?\s*$"),
]


class Scorer:
    name = "base"

    def parse(self, text: str, valid: list[str], sample: Sample | None = None) -> str | None:
        """从自由文本解析出选项字母。logits 读法不需要，返回值不会用到。"""
        return None

    def score(self, pred: str | None, gold: str | None) -> bool:
        return pred is not None and pred == gold


@register("scoring", "letter_match")
class LetterMatchScorer(Scorer):
    name = "letter_match"


@register("scoring", "regex_letter")
class RegexLetterScorer(Scorer):
    """宽松解析：显式 "answer is X" → 最后一个独立大写字母 → 括号字母。"""

    name = "regex_letter"

    def parse(self, text: str, valid: list[str], sample: Sample | None = None) -> str | None:
        for pattern in PATTERNS:
            hits = [m.group(1) for m in pattern.finditer(text) if m.group(1) in valid]
            if hits:
                return hits[-1]
        loose = [m.group(0) for m in re.finditer(r"(?<![A-Za-z])[A-J](?![A-Za-z])", text)
                 if m.group(0) in valid]
        if loose:
            return loose[-1]
        for m in reversed(list(re.finditer(r"\(([A-J])\)", text))):
            if m.group(1) in valid:
                return m.group(1)
        return None


@register("scoring", "official")
class OfficialParserScorer(Scorer):
    """MMMU 官方解析；随机兜底按题 id 固定种子，可复现。"""

    name = "official"

    def __init__(self, **options):
        self.used_fallback = 0

    def parse(self, text: str, valid: list[str], sample: Sample | None = None) -> str | None:
        qid = sample.id if sample else ""
        index2ans = {o.label: o.text for o in sample.options} if sample else {}
        pred, fallback = parse_multi_choice_official(text, valid, index2ans, qid=qid)
        self.used_fallback += int(fallback)
        return pred
