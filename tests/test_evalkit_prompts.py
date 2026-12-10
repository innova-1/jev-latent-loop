"""evalkit 题面必须与现有 jev/prompts.py 逐字一致（否则历史结果不可比）。"""
import pytest

from jev import paths, prompts
from jev.evalkit.adapters.prompts import PRESETS, PromptBuilder, make_spec
from jev.evalkit.adapters.datasets import record_to_sample
from jev.evalkit.config import PromptConfig
from jev.evalkit.types import Option, Sample


class _FakeProc:
    """模拟 chat template：把消息拼成可检查的字符串，system 用 <|system|> 标记。"""

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert not tokenize and add_generation_prompt
        chunks = []
        for m in messages:
            content = m["content"]
            if isinstance(content, str):
                chunks.append(f"<|{m['role']}|>{content}")
            else:
                text = "".join(c.get("text", "<image>") for c in content)
                chunks.append(f"<|{m['role']}|>{text}")
        return "".join(chunks) + "<|assistant|>"


@pytest.fixture(scope="module")
def recs():
    if not paths.EVAL_MMMU.exists():
        pytest.skip("eval_mmmu.jsonl 不存在")
    from jev.data import load_jsonl
    return load_jsonl(paths.EVAL_MMMU, limit=60)


@pytest.mark.parametrize("style", ["fig", "fig_answer", "fig_letter", "official"])
def test_body_matches_existing_prompts(recs, style):
    """四段拼接结果与旧实现逐字相同。"""
    builder = PromptBuilder(make_spec(PromptConfig(style=style)))
    for rec in recs:
        sample = record_to_sample(rec)
        assert builder.body(sample) == prompts.build_body(rec, style)


@pytest.mark.parametrize("style", ["fig", "fig_answer", "fig_letter", "official"])
def test_rendered_text_matches_existing_prompts(recs, style):
    """chat template 之后拼 answer_suffix 的位置也一致。"""
    proc = _FakeProc()
    builder = PromptBuilder(make_spec(PromptConfig(style=style)))
    for rec in recs:
        sample = record_to_sample(rec)
        want = prompts.build_prompt(proc, rec, style, with_image=bool(sample.images))
        assert builder.build(sample, proc, with_image=bool(sample.images)).text == want


def test_answer_suffix_is_after_template():
    builder = PromptBuilder(make_spec(PromptConfig(style="fig_letter")))
    sample = Sample(id="x", question="q", options=[Option("A", "x")], answer="A")
    parts = builder.build(sample, _FakeProc(), with_image=False)
    assert parts.text.endswith("<|assistant|>Answer:")
    assert parts.answer_suffix == "Answer:"


def test_system_prompt_is_first_message():
    builder = PromptBuilder(make_spec(PromptConfig(style="fig_letter")), system="你是答题器。")
    sample = Sample(id="x", question="q", options=[Option("A", "x")], answer="A")
    parts = builder.build(sample, _FakeProc(), with_image=False)
    assert parts.messages[0] == {"role": "system", "content": "你是答题器。"}
    assert parts.messages[1]["role"] == "user"
    assert parts.text.startswith("<|system|>你是答题器。")


def test_multi_image_placeholders():
    """多图题按图片数量插入占位符，顺序与 sample.images 一致。"""
    builder = PromptBuilder(make_spec(PromptConfig(style="fig_letter")))
    sample = Sample(id="x", question="q", options=[Option("A", "x")], images=["a.png", "b.png"])
    parts = builder.build(sample, _FakeProc(), with_image=True)
    content = parts.messages[-1]["content"]
    assert [c["type"] for c in content] == ["image", "image", "text"]


def test_custom_template_overrides_preset():
    cfg = PromptConfig(style="fig_letter", body_template="{question}\n{options}",
                       option_format="{label}. {text}", instruction="请作答。",
                       instruction_separator="\n\n", answer_suffix="")
    builder = PromptBuilder(make_spec(cfg))
    sample = Sample(id="x", question="Q", options=[Option("A", "甲"), Option("B", "乙")])
    assert builder.body(sample) == "Q\nA. 甲\nB. 乙\n\n请作答。"


def test_unknown_style_raises():
    with pytest.raises(ValueError, match="prompt.style"):
        make_spec(PromptConfig(style="nope"))


def test_presets_are_immutable_and_complete():
    for name in ("fig", "fig_answer", "fig_letter", "official"):
        assert name in PRESETS
        assert "{question}" in PRESETS[name].body_template
