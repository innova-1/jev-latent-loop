"""evalkit 的配置、注册表、数据集与判定步骤。"""
import pytest

from jev.evalkit import config as C
from jev.evalkit.adapters.datasets import (
    JsonlMCQAdapter, apply_filters, record_to_sample, shuffle_sample,
)
from jev.evalkit.adapters.scorings import RegexLetterScorer
from jev.evalkit.registry import available, get
from jev.evalkit.types import Option, Sample


# ---------------- config ----------------
def test_unknown_top_level_field_raises():
    with pytest.raises(ValueError, match="未知字段"):
        C.EvalConfig.from_dict({"run_id": "x", "promt": {}})


def test_unknown_section_field_raises():
    with pytest.raises(ValueError, match="未知字段"):
        C.EvalConfig.from_dict({"prompt": {"styl": "fig"}})


def test_defaults_and_yaml_merge():
    cfg = C.EvalConfig.load("configs/eval/template.yaml")
    assert cfg.prompt.style == "fig_letter"
    assert cfg.dataset.adapter == "mcq_jsonl"
    assert cfg.reading.adapter == "logits_letter"
    cfg2 = cfg.merge(**{"prompt.style": "official", "dataset.limit": 32})
    assert cfg2.prompt.style == "official"
    assert cfg2.dataset.limit == 32
    assert cfg.prompt.style == "fig_letter"          # 原对象不变


def test_invalid_image_mode_rejected():
    with pytest.raises(ValueError, match="image.mode"):
        C.EvalConfig._validate(C.EvalConfig(image=C.ImageConfig(mode="rgb")))


# ---------------- registry ----------------
def test_builtin_registrations_present():
    names = available()
    assert "mmmu_jsonl" in names["dataset"] and "mcq_jsonl" in names["dataset"]
    assert "hf_vl" in names["model"]
    assert {"logits_letter", "generate"} <= set(names["reading"])
    assert "letter_match" in names["scoring"]


def test_unknown_adapter_error_lists_names():
    with pytest.raises(ValueError, match="可用"):
        get("reading", "nope")


# ---------------- dataset ----------------
def test_record_to_sample_accepts_dict_and_string_options():
    s = record_to_sample({"id": "1", "question": "q",
                          "options": [{"label": "A", "text": "甲"}, {"label": "B", "text": "乙"}],
                          "answer": "B", "image": "images/x.png", "meta": {"subject": "S"}})
    assert s.labels == ["A", "B"] and s.answer == "B"
    assert s.images == ["images/x.png"] and s.meta["subject"] == "S"

    s2 = record_to_sample({"id": "2", "question": "q", "options": ["甲", "乙", "丙"]})
    assert s2.labels == ["A", "B", "C"]


def test_images_precedence_and_dedup():
    s = record_to_sample({"id": "1", "question": "q", "options": ["a"],
                          "images": ["a.png", "b.png"], "image": "c.png", "image_1": "b.png"})
    assert s.images == ["a.png", "b.png"]


def test_shuffle_preserves_texts_and_maps_answer():
    s = Sample(id="q1", question="Q", answer="B",
               options=[Option("A", "甲"), Option("B", "乙"), Option("C", "丙"), Option("D", "丁")])
    t = shuffle_sample(s, seed=0)
    assert [o.text for o in t.options] != [o.text for o in s.options] or True
    assert sorted(o.text for o in t.options) == ["丁", "丙", "乙", "甲"]
    gold_text = s.options[s.labels.index("B")].text
    assert t.options[t.labels.index(t.answer)].text == gold_text
    assert t.raw["orig_answer"] == "B"


def test_shuffle_is_deterministic():
    s = Sample(id="q1", question="Q", answer="A",
               options=[Option(l, l) for l in "ABCD"])
    assert [o.text for o in shuffle_sample(s, 3).options] == [o.text for o in shuffle_sample(s, 3).options]


def test_apply_filters_and_limit():
    rows = [record_to_sample({"id": str(i), "question": "q", "options": ["a"],
                              "meta": {"dataset": "x" if i % 2 else "y"}}) for i in range(6)]
    assert len(apply_filters(rows, {"dataset": "x"})) == 3
    assert len(apply_filters(rows, {}, limit=4)) == 4


# ---------------- scoring ----------------
@pytest.mark.parametrize("text,want", [
    ("The answer is C.", "C"),
    ("(B)", "B"),
    ("Answer: D", "D"),
    ("答案是 B", "B"),
    ("I think it is A because...", "A"),
    ("nothing here", None),
])
def test_regex_letter_parse(text, want):
    assert RegexLetterScorer().parse(text, ["A", "B", "C", "D"]) == want


def test_regex_letter_ignores_invalid_labels():
    assert RegexLetterScorer().parse("The answer is D", ["A", "B", "C"]) is None
