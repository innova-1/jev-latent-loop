"""official 风格 prompt 与解析必须与 MMMU 官方代码一致（官方仓库克隆在 /home/yanjc/MMMU，缺失则跳过）。"""
import importlib.util, random, sys
from pathlib import Path

import pytest

from jev import data, paths, prompts
from jev.official_parse import parse_multi_choice_official

OFF = Path("/home/yanjc/MMMU/mmmu")
pytestmark = pytest.mark.skipif(not OFF.exists(), reason="官方 MMMU 仓库不在")


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, OFF / rel)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


@pytest.fixture(scope="module")
def rows():
    return data.load_jsonl(paths.EVAL_MMMU, limit=200)


def test_prompt_matches_official_construct_prompt(rows):
    import yaml
    cfg = yaml.safe_load(open(OFF / "configs/llava1.5.yaml"))
    cfg = {k: (v[0] if isinstance(v, list) else v) for k, v in cfg.items()}
    try:
        du = _load("off_data_utils", "utils/data_utils.py")
    except Exception as e:
        pytest.skip(f"官方 data_utils 依赖不全：{e}")
    for r in rows:
        sample = {"question": r["question"], "options": repr([o["text"] for o in r["options"]]),
                  "question_type": "multiple-choice", "answer": r["answer"]}
        want = du.construct_prompt(sample, cfg)["final_input_prompt"]
        assert prompts.build_body(r, "official") == want


def test_parser_matches_official(rows):
    eu = _load("off_eval_utils", "utils/eval_utils.py")
    replies = ["B", "(C)", "The answer is (A).", "I think it is D", "no idea at all about this one really",
               " B ", "A and then finally (D)", "", "Because 2 + 2 = 4, the content of option two is right"]
    for r in rows[:30]:
        labels = [o["label"] for o in r["options"]]
        i2a = {o["label"]: o["text"] for o in r["options"]}
        for rep in replies:
            got, fb = parse_multi_choice_official(rep, labels, i2a, r["id"])
            random.seed(42)
            want = eu.parse_multi_choice_response(rep, labels, i2a)
            if not fb:                       # 兜底随机时官方用全局 random，无法逐值比较，只检查合法
                assert got == want, (rep, got, want)
            else:
                assert got in labels


def test_fallback_deterministic():
    a = parse_multi_choice_official("zzz", ["A", "B", "C", "D"], {}, "id1")
    assert a == parse_multi_choice_official("zzz", ["A", "B", "C", "D"], {}, "id1") and a[1] is True
