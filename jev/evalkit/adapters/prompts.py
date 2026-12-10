"""evalkit.adapters.prompts —— 题面构成显式化。

一道题的最终文本由五部分拼成，任何一部分都可以在 CONFIG 里单独改：

    [system]        config.prompt.system（可选）
    [body]          body_template.format(question=..., options=...)
    [instruction]   追加在 body 之后的指令句（可选）
    [answer_suffix] 拼在 chat template 之后、assistant 轮内部，如 "Answer:"
    [messages]      [{role: system}, {role: user, content: [image?..., text]}]

预设风格（与旧 jev/prompts.py 逐字一致，见 tests/test_evalkit_prompts.py）：

    fig          论文 Figure 10 题面
    fig_answer   fig + "Answer:"
    fig_letter   fig + 指令句 + "Answer:"     ← 训练/评测默认
    official     MMMU 官方 construct_prompt

自定义题面：只写 config.prompt.body_template / instruction / answer_suffix 即可，
其中 body_template 支持 {question} 与 {options} 两个占位符。
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from ..types import PromptParts, Sample

LETTERS = [chr(ord("A") + i) for i in range(24)]
LETTER_INSTRUCTION = "Reply with the option's letter only, no explanation."
OFFICIAL_INSTRUCTION = "Answer with the option's letter from the given choices directly."


@dataclass(frozen=True)
class PromptSpec:
    """题面模板。所有字段都是纯文本，不含任何模型/数据特定逻辑。"""

    body_template: str
    option_format: str = "({label}) {text}"
    option_separator: str = "\n"
    instruction: str | None = None
    instruction_separator: str = "\n"
    answer_suffix: str = ""

    def render_body(self, sample: Sample) -> str:
        options = self.option_separator.join(
            self.option_format.format(label=o.label, text=o.text) for o in sample.options
        )
        body = self.body_template.format(question=sample.question, options=options)
        if self.instruction:
            body += self.instruction_separator + self.instruction
        return body


# 预设风格。键名同时是 CONFIG 里 prompt.style 的取值。
PRESETS: dict[str, PromptSpec] = {
    "fig": PromptSpec(body_template="Question: {question}\nOption:\n{options}"),
    "fig_answer": PromptSpec(
        body_template="Question: {question}\nOption:\n{options}",
        answer_suffix="Answer:",
    ),
    "fig_letter": PromptSpec(
        body_template="Question: {question}\nOption:\n{options}",
        instruction=LETTER_INSTRUCTION,
        answer_suffix="Answer:",
    ),
    # 官方模板每行选项自带 "\n"，选项之间不再额外分隔，因此与指令之间是空行
    "official": PromptSpec(
        body_template="{question}\n{options}",
        option_format="({label}) {text}\n",
        option_separator="",
        instruction=OFFICIAL_INSTRUCTION,
    ),
}


def make_spec(cfg) -> PromptSpec:
    """从 config.prompt 解析出 PromptSpec：预设为底，非 None 字段覆盖。"""
    if cfg.style not in PRESETS:
        raise ValueError(f"未知 prompt.style={cfg.style!r}；可用：{sorted(PRESETS)}")
    spec = PRESETS[cfg.style]
    overrides = {
        "body_template": cfg.body_template,
        "option_format": cfg.option_format,
        "option_separator": cfg.option_separator,
        "instruction": cfg.instruction,
        "instruction_separator": cfg.instruction_separator,
        "answer_suffix": cfg.answer_suffix,
    }
    return replace(spec, **{k: v for k, v in overrides.items() if v is not None})


class PromptBuilder:
    """把 Sample 变成 PromptParts。唯一的题面来源。"""

    def __init__(self, spec: PromptSpec, system: str | None = None):
        self.spec = spec
        self.system = system

    # ---------- 分步构造（每一步都可单独测） ----------
    def body(self, sample: Sample) -> str:
        return self.spec.render_body(sample)

    def messages(self, sample: Sample, with_image: bool = True) -> list[dict]:
        content: list[dict] = []
        if with_image:
            # 多图题：每张图一个占位符，顺序与 sample.images 一致
            content.extend({"type": "image"} for _ in sample.images)
        content.append({"type": "text", "text": self.body(sample)})
        msgs = []
        if self.system:
            msgs.append({"role": "system", "content": self.system})
        msgs.append({"role": "user", "content": content})
        return msgs

    def render(self, processor, messages: list[dict]) -> str:
        """用模型的 chat template 渲染，再拼 answer_suffix（必须在模板之后拼）。"""
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return text + self.spec.answer_suffix

    # ---------- 对外的单一入口 ----------
    def build(self, sample: Sample, processor, with_image: bool = True) -> PromptParts:
        messages = self.messages(sample, with_image)
        return PromptParts(
            system=self.system,
            body=self.body(sample),
            answer_suffix=self.spec.answer_suffix,
            messages=messages,
            text=self.render(processor, messages),
        )
