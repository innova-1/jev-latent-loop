import json

import pytest

from jev import tracking


def test_registry_append(tmp_path):
    reg = tmp_path / "registry.jsonl"
    tracking.append_registry({"run_id": "a", "acc": 0.5}, reg)
    tracking.append_registry({"run_id": "b"}, reg)
    rows = [json.loads(l) for l in reg.read_text().splitlines()]
    assert [r["run_id"] for r in rows] == ["a", "b"] and rows[0]["acc"] == 0.5
    assert {"ts", "host", "user", "code"} <= set(rows[0])
    with pytest.raises(ValueError):
        tracking.append_registry({"acc": 1}, reg)


def test_fingerprint_stable_and_disabled_tracker():
    assert tracking.code_fingerprint() == tracking.code_fingerprint()
    t = tracking.init_tracker("x", "g", {}, enabled=False)
    t.log({"a": 1}); t.summary({"a": 1}); t.finish()          # 空操作不报错
    assert t.url == ""
