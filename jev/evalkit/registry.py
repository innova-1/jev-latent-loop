"""evalkit.registry —— 每个步骤按 CONFIG 选择实现。

CONFIG 里每一步只写一个名字：

    dataset: { adapter: mmmu_jsonl }
    model:   { adapter: hf_vl }
    reading: { adapter: logits_letter }
    scoring: { adapter: letter_match }

新增实现：在对应模块里加一行装饰器，名字自动进入注册表，流水线代码一行不改。

    from jev.evalkit.registry import register

    @register("dataset", "my_dataset")
    class MyDataset(DatasetAdapter):
        ...

查询可用实现：`python eval/run_eval.py --list`。
"""
from __future__ import annotations

from typing import Callable

STEPS = ("dataset", "model", "reading", "scoring")

_REGISTRY: dict[str, dict[str, type]] = {s: {} for s in STEPS}


def register(step: str, name: str) -> Callable[[type], type]:
    """把类注册到某一步。同一步内名字不能重复（重复即报错，避免静默覆盖）。"""
    if step not in _REGISTRY:
        raise ValueError(f"未知步骤 {step!r}，可选 {STEPS}")

    def deco(cls: type) -> type:
        if name in _REGISTRY[step]:
            raise ValueError(f"{step}:{name} 已注册（{_REGISTRY[step][name].__name__}）")
        _REGISTRY[step][name] = cls
        return cls

    return deco


def available(step: str | None = None) -> dict[str, list[str]]:
    if step:
        return {step: sorted(_REGISTRY[step])}
    return {s: sorted(names) for s, names in _REGISTRY.items()}


def get(step: str, name: str) -> type:
    """按名字取实现类。名字写错时报错信息里列出全部可用名字。"""
    if step not in _REGISTRY:
        raise ValueError(f"未知步骤 {step!r}，可选 {STEPS}")
    cls = _REGISTRY[step].get(name)
    if cls is None:
        raise ValueError(
            f"{step} 步骤没有名为 {name!r} 的适配器；可用：{sorted(_REGISTRY[step])}。"
            f"新增方法见 docs/evalkit.md 的「扩展」一节。"
        )
    return cls
