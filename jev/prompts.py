"""prompts.py —— 题面的唯一来源（训练、评测、playground 共用）。

只加格式，不改题目/选项/答案文字。风格与旧脚本完全对齐（tests/test_prompts.py 逐字比对）：
  fig         论文 Figure 10 题面：  Question: ... / Option: / (A) ...
  fig_answer  fig + 在 assistant 轮内部拼 "Answer:"
  fig_letter  fig + "Reply with the option's letter only, no explanation." + "Answer:"
  official    MMMU 官方 construct_prompt（configs/llava1.5.yaml）：
              "{question}\n(A) x\n(B) y\n\nAnswer with the option's letter from the given choices directly."，无 Answer: 后缀
关键：Answer: 必须拼在 chat template 之后（assistant 轮内部），否则模型会先长篇推理。
"""
from __future__ import annotations

LETTERS = [chr(ord("A") + i) for i in range(24)]
STYLES = ("fig", "fig_answer", "fig_letter", "official")
LETTER_INSTRUCTION = "Reply with the option's letter only, no explanation."


def option_block(rec: dict) -> str:
    return "\n".join(f"({o['label']}) {o['text']}" for o in rec["options"])


OFFICIAL_INSTRUCTION = "Answer with the option's letter from the given choices directly."


def build_body(rec: dict, style: str = "fig_letter") -> str:
    if style not in STYLES:
        raise ValueError(f"未知 prompt 风格 {style}，可选 {STYLES}")
    if style == "official":
        # 官方模板 "{}\n{}\nAnswer ..."：每个选项以 "\n" 结尾，所以选项块与指令之间是空一行
        example = "".join(f"({o['label']}) {o['text']}\n" for o in rec["options"])
        return f"{rec['question']}\n{example}\n{OFFICIAL_INSTRUCTION}"
    body = f"Question: {rec['question']}\nOption:\n{option_block(rec)}"
    if style == "fig_letter":
        body += "\n" + LETTER_INSTRUCTION
    return body


def answer_suffix(style: str) -> str:
    return "Answer:" if style in ("fig_answer", "fig_letter") else ""


def build_messages(rec: dict, style: str = "fig_letter", with_image: bool = True) -> list:
    content = []
    if with_image and rec.get("image"):
        content.append({"type": "image"})
    content.append({"type": "text", "text": build_body(rec, style)})
    return [{"role": "user", "content": content}]


def build_prompt(proc, rec: dict, style: str = "fig_letter", with_image: bool = True) -> str:
    """chat template 渲染后拼 Answer: 后缀，返回送进 processor 的完整文本。"""
    text = proc.apply_chat_template(build_messages(rec, style, with_image),
                                    tokenize=False, add_generation_prompt=True)
    return text + answer_suffix(style)
