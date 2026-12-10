import pytest
from PIL import Image

from jev import data, paths


def _rec(n=4, ans="C"):
    return {"id": "x1", "question": "q", "answer": ans,
            "options": [{"label": chr(65 + i), "text": f"opt{i}"} for i in range(n)]}


def test_shuffle_keeps_gold_text_and_labels():
    r = _rec()
    gold_text = r["options"][2]["text"]
    for seed in range(20):
        s = data.shuffle_options(r, seed)
        assert [o["label"] for o in s["options"]] == ["A", "B", "C", "D"]
        assert sorted(o["text"] for o in s["options"]) == sorted(o["text"] for o in r["options"])
        assert {o["label"]: o["text"] for o in s["options"]}[s["answer"]] == gold_text
        assert s["orig_answer"] == "C"
    assert r["answer"] == "C" and r["options"][0]["text"] == "opt0"     # 原记录不被改


def test_shuffle_deterministic_and_varies():
    r = _rec()
    assert data.shuffle_options(r, 3) == data.shuffle_options(r, 3)
    assert len({tuple(o["text"] for o in data.shuffle_options(r, s)["options"]) for s in range(30)}) > 1


def test_split_dev():
    rows = [{"id": i} for i in range(100)]
    tr, dv = data.split_dev(rows, 0.05, seed=1)
    assert len(dv) == 5 and len(tr) == 95
    assert not {r["id"] for r in tr} & {r["id"] for r in dv}
    assert data.split_dev(rows, 0.05, seed=1) == (tr, dv)
    assert data.split_dev(rows, 0)[1] == []


def test_fit_pixels():
    im = Image.new("RGB", (2000, 1000))
    out = data.fit_pixels(im, 512 * 28 * 28)
    assert out.size[0] * out.size[1] <= 512 * 28 * 28 and abs(out.size[0] / out.size[1] - 2) < 0.05
    assert data.fit_pixels(im, None).size == (2000, 1000)
    small = Image.new("RGB", (100, 100))
    assert data.fit_pixels(small, 512 * 28 * 28).size == (100, 100)


def test_load_image_modes(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "DATA", tmp_path)
    Image.new("RGB", (60, 40), (10, 200, 30)).save(tmp_path / "a.png")
    rec = {"image": "a.png"}
    assert data.load_image(rec).size == (60, 40)
    g = data.load_image(rec, mode="gray")
    assert g.size == (60, 40) and g.getpixel((0, 0)) == (127, 127, 127)
    assert data.load_image(rec, mode="none") is None
    assert data.load_image({"image": None}) is None
    assert data.load_image({"image": "missing.png"}) is None


def test_letter_ids_single_token():
    tp = paths.MODELS / "Qwen2.5-VL-3B-Instruct"
    if not tp.exists():
        pytest.skip("模型不在")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(tp), local_files_only=True)
    target, forms = data.letter_ids(tok)
    assert all(L in target for L in "ABCD")
    assert all(len(forms[L]) >= 1 for L in "ABCD")
    assert len({target[L] for L in "ABCD"}) == 4
