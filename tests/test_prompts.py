"""训练/评测题面一致性：新 prompts.py 必须与旧脚本逐字相同（旧脚本冻结，作为参照）。"""
import importlib.util, sys
import pytest

from jev import paths, prompts
from jev.data import load_jsonl

LEGACY = paths.REPO / "scripts"


def _legacy(name):
    sys.path.insert(0, str(LEGACY))
    spec = importlib.util.spec_from_file_location(f"legacy_{name}", LEGACY / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def rows():
    if not paths.EVAL_MMMU.exists():
        pytest.skip("eval_mmmu.jsonl 不存在")
    return load_jsonl(paths.EVAL_MMMU, limit=100)


def test_body_matches_legacy_train(rows):
    legacy = _legacy("train_lora")
    for r in rows:
        assert prompts.build_body(r, "fig_letter") == legacy.build_body(r, "sft")


def test_body_matches_legacy_eval(rows):
    legacy = _legacy("eval_baseline")
    for r in rows:
        for style in ("fig", "fig_letter"):
            want = legacy.build_prompt(r, style)[0]["content"][-1]["text"]
            assert prompts.build_body(r, style) == want


def test_suffix_and_styles():
    assert prompts.answer_suffix("fig") == ""
    assert prompts.answer_suffix("fig_answer") == "Answer:"
    assert prompts.answer_suffix("fig_letter") == "Answer:"
    with pytest.raises(ValueError):
        prompts.build_body({"question": "q", "options": []}, "nope")


def test_messages_image_switch():
    rec = {"question": "q", "options": [{"label": "A", "text": "x"}], "image": "images/a.png"}
    assert prompts.build_messages(rec)[0]["content"][0] == {"type": "image"}
    assert all(c["type"] == "text" for c in prompts.build_messages(rec, with_image=False)[0]["content"])
    rec["image"] = None
    assert all(c["type"] == "text" for c in prompts.build_messages(rec)[0]["content"])


class _FakeProc:
    def apply_chat_template(self, msgs, tokenize, add_generation_prompt):
        assert not tokenize and add_generation_prompt
        return "<|user|>" + msgs[0]["content"][-1]["text"] + "<|assistant|>"


def test_answer_after_template():
    rec = {"question": "q", "options": [{"label": "A", "text": "x"}], "image": None}
    p = prompts.build_prompt(_FakeProc(), rec, "fig_letter")
    assert p.endswith("<|assistant|>Answer:")      # Answer: 在 assistant 轮内部
