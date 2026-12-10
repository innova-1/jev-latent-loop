"""evalkit.adapters.datasets —— 数据集适配器：任何格式 → list[Sample]。

适配器只做三件事：读文件、把字段映射到 Sample、应用 CONFIG 里的过滤/打乱。
统一 schema（jsonl 每行一个 JSON 对象）：

    id        str   必填，唯一
    question  str   必填
    options   list  必填，[{"label": "A", "text": "..."}] 或 ["...", "..."]（按下标自动编号）
    answer    str   可选，gold 标签；无监督集可省略
    image     str   可选，相对 paths.DATA 的图片路径
    images    list  可选，多图题的路径列表（优先于 image）
    image_1..image_7   兼容 MMMU 官方 parquet 的字段命名
    meta      dict  可选，原样带到 Prediction 侧做分组统计

新增数据集（例如官方 parquet 目录）：
    1. 继承 DatasetAdapter，实现 load(cfg) -> list[Sample]
    2. @register("dataset", "my_name")
    3. CONFIG 里写 dataset.adapter: my_name
参考 jev/evalkit/extensions/dataset_parquet_template.py。
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from ... import paths
from ..config import DatasetConfig
from ..registry import register
from ..types import Option, Sample


class DatasetAdapter:
    """数据集适配器基类。子类只需实现 load()。"""

    name = "base"

    def __call__(self, cfg: DatasetConfig) -> list[Sample]:
        samples = self.load(cfg)
        samples = apply_filters(samples, cfg.filter, cfg.limit)
        if cfg.shuffle_seed is not None:
            samples = [shuffle_sample(s, cfg.shuffle_seed) for s in samples]
        return samples

    def load(self, cfg: DatasetConfig) -> list[Sample]:   # pragma: no cover - 抽象
        raise NotImplementedError


def _as_options(raw: Any) -> list[Option]:
    """[{"label","text"}] 与 ["a","b"] 两种写法都接受。"""
    if not raw:
        return []
    out: list[Option] = []
    for i, item in enumerate(raw):
        if isinstance(item, dict):
            out.append(Option(label=str(item["label"]), text=str(item["text"])))
        else:
            out.append(Option(label=chr(ord("A") + i), text=str(item)))
    return out


def _as_images(rec: dict) -> list[str]:
    """收集图片路径：images > image > image_1..image_7，去重保序。"""
    got: list[str] = []
    if isinstance(rec.get("images"), list):
        got.extend(str(p) for p in rec["images"] if p)
    elif rec.get("image"):
        got.append(str(rec["image"]))
    for i in range(1, 8):
        p = rec.get(f"image_{i}")
        if isinstance(p, str) and p:
            got.append(p)
    seen, out = set(), []
    for p in got:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def record_to_sample(rec: dict) -> Sample:
    """统一 schema 的一条记录 → Sample。自定义数据集若字段名不同，只需换这一层。"""
    return Sample(
        id=str(rec["id"]),
        question=str(rec["question"]),
        options=_as_options(rec["options"]),
        answer=rec.get("answer"),
        images=_as_images(rec),
        meta=rec.get("meta") or {},
        raw=rec,
    )


def apply_filters(samples: list[Sample], filters: dict[str, Any], limit: int = 0) -> list[Sample]:
    """按 Sample.meta / raw 顶层字段做等值过滤，再截断。"""
    for key, want in filters.items():
        samples = [s for s in samples if (s.meta.get(key, s.raw.get(key)) == want)]
    return samples[:limit] if limit else samples


def shuffle_sample(sample: Sample, seed: int) -> Sample:
    """随机重排选项文字，但标签保持 A,B,C… 顺序，gold 随之映射。

    与旧 jev/data.py:shuffle_options 同语义：只换文字位置，不改文字本身。
    随机种子由 (seed, sample.id) 决定，因此可复现且不受样本顺序影响。
    """
    rng = random.Random(f"{seed}-{sample.id}")
    labels = sample.labels
    texts = [o.text for o in sample.options]
    gold_i = labels.index(sample.answer) if sample.answer in labels else None
    perm = list(range(len(texts)))
    rng.shuffle(perm)
    new_options = [Option(label=labels[j], text=texts[p]) for j, p in enumerate(perm)]
    new_answer = labels[perm.index(gold_i)] if gold_i is not None else None
    raw = dict(sample.raw, orig_answer=sample.answer)
    return Sample(
        id=sample.id, question=sample.question, options=new_options, answer=new_answer,
        images=list(sample.images), meta=dict(sample.meta), raw=raw,
    )


def load_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


@register("dataset", "mcq_jsonl")
class JsonlMCQAdapter(DatasetAdapter):
    """通用 jsonl 选择题集（本仓库 MMLU / ScienceQA / ChartQA / MMMU 均为此格式）。"""

    name = "mcq_jsonl"

    def load(self, cfg: DatasetConfig) -> list[Sample]:
        if not cfg.path:
            raise ValueError("dataset.path 为空")
        return [record_to_sample(r) for r in load_jsonl(cfg.path)]


@register("dataset", "mmmu_jsonl")
class MMMUJsonlAdapter(JsonlMCQAdapter):
    """MMMU validation（816 条 MCQ）。与通用 jsonl 相同，单独命名便于在报告里识别。

    注意：当前 jsonl 每条只有一个 image 字段；官方 val 有 42 道多图题，
    若要多图评测需先重建 jsonl（改数据需用户确认）。本适配器已支持 images 列表。
    """

    name = "mmmu_jsonl"
