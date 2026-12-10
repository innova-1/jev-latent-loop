"""evalkit.types —— 流水线里唯一的三种数据结构。

    Sample ──(PromptBuilder)──> PromptParts ──(ModelAdapter)──> model inputs
                                                      │
                                                      ▼
                                                  Prediction

每一"步"的适配器（dataset / prompt / model / reading / scoring）都只读写
这三种类型，因此各步骤互相不知道对方的实现细节：

  · 换数据集  → 写一个 DatasetAdapter，返回 list[Sample]
  · 换题面    → 改 config.prompt（或写自定义 PromptSpec），不改代码
  · 换模型    → 写一个 ModelAdapter，输入 PromptParts、输出 logits/tokens
  · 换读法    → 写一个 Reading，输入 PromptParts、输出 list[Prediction]
  · 换判定    → 写一个 Scorer，输入 (pred, gold) 输出 bool

新增步骤实现时不要往这里加字段；这里的字段是所有实现共同的语言。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Option:
    """一个选项。label 是送给模型/用于判定的字母，text 只用于拼题面。"""

    label: str
    text: str


@dataclass
class Sample:
    """一道题。数据集适配器的唯一产物。

    images 是相对 paths.DATA 的路径列表；空列表表示无图。
    多图题必须有多个元素——模型适配器会按数量插入对应个图像占位符。
    """

    id: str
    question: str
    options: list[Option]
    answer: str | None = None          # gold；无监督集可为 None
    images: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)   # 原始记录，留作自定义适配器使用

    @property
    def labels(self) -> list[str]:
        return [o.label for o in self.options]


@dataclass
class PromptParts:
    """题面的四段构成，拆开存是为了让每一段都能单独被看到、被改、被测试。

    最终送给模型的文本 = chat_template(system + user) + answer_suffix。
        system          系统提示词（None 表示不加 system 消息）
        body            题目正文（已含选项块，见 adapters/prompts.py）
        answer_suffix   拼在 assistant 轮内部的引导串，如 "Answer:"
        messages        chat template 的输入（尚未渲染）
        text            渲染后的最终字符串（含 answer_suffix）
    """

    system: str | None
    body: str
    answer_suffix: str
    messages: list[dict]
    text: str

    def describe(self) -> str:
        """人类可读的题面全貌，供 --show-prompt 使用。"""
        bar = "-" * 68
        return "\n".join([
            bar, "[system]", repr(self.system), bar,
            "[body / 用户消息]", self.body, bar,
            "[answer_suffix] （拼在 assistant 轮内部）", repr(self.answer_suffix), bar,
            "[messages]", self._dump_messages(), bar,
            "[最终文本 text]", self.text, bar,
        ])

    def _dump_messages(self) -> str:
        out = []
        for m in self.messages:
            content = m["content"]
            if isinstance(content, str):
                out.append(f"  {m['role']}: {content!r}")
            else:
                parts = [c.get("text", f"<{c.get('type')}>") for c in content]
                out.append(f"  {m['role']}: {parts}")
        return "\n".join(out)


@dataclass
class Prediction:
    """一道题的读取结果。读法适配器的唯一产物。

    scores  选项字母 → 概率/分数（生成式读法可为空）
    text    生成式读法的原始输出（logits 读法为 None）
    extra   读法特有字段（margin、letter_mass、原始 token 等）
    """

    id: str
    pred: str | None
    gold: str | None
    ok: bool
    scores: dict[str, float] = field(default_factory=dict)
    text: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_row(self) -> dict:
        """写 jsonl 的一行。字段保持与旧脚本兼容（id/pred/gold/ok/probs/...）。"""
        row = {
            "id": self.id,
            "pred": self.pred,
            "gold": self.gold,
            "ok": self.ok,
            "probs": {k: round(v, 4) for k, v in self.scores.items()},
        }
        if self.text is not None:
            row["text"] = self.text
        row.update(self.extra)
        return row
