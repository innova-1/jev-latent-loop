"""evalkit.config —— 全部可调项，一处定义、YAML 覆盖、命令行再覆盖。

配置按"步骤"分组，每组里 `adapter` 决定用哪个实现，其余字段是该实现的参数。
未知字段会直接报错（拼错名字不会被静默忽略）。

    run_id: demo
    group: s1-baseline
    dataset:  { adapter: mmmu_jsonl, path: ..., limit: 0 }
    image:    { mode: real, max_tokens: 512 }
    prompt:   { style: fig_letter, system: null, ... }
    model:    { adapter: hf_vl, name: Qwen2.5-VL-3B-Instruct, lora: null }
    reading:  { adapter: logits_letter, batch_size: 8 }
    scoring:  { adapter: letter_match }
    output:   { dir: ..., register: true, wandb_mode: disabled }

优先级：dataclass 默认值 < YAML < 命令行覆盖。
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .. import paths


@dataclass
class DatasetConfig:
    adapter: str = "mcq_jsonl"
    path: str | None = None                 # jsonl 路径；None 时由适配器决定默认值
    limit: int = 0                          # 0 = 全部
    filter: dict[str, Any] = field(default_factory=dict)   # 字段等值过滤，如 {dataset: mmmu}
    shuffle_seed: int | None = None         # 选项随机重排（位置偏置检验）
    options: dict[str, Any] = field(default_factory=dict)  # 适配器私有参数


@dataclass
class ImageConfig:
    mode: str = "real"                      # real | gray | none
    max_tokens: int = 512                   # 视觉 token 上限；0 = 原图
    # 换算公式：max_pixels = max_tokens * 28 * 28（Qwen-VL 系列一个视觉 token = 28×28 像素）


@dataclass
class PromptConfig:
    style: str = "fig_letter"               # 预设风格，见 adapters/prompts.py: PRESETS
    system: str | None = None               # 系统提示词；None = 不发送 system 消息
    # 以下任一项非 None 即覆盖预设风格的对应字段（自定义题面用）
    body_template: str | None = None
    option_format: str | None = None
    option_separator: str | None = None
    instruction: str | None = None
    instruction_separator: str | None = None
    answer_suffix: str | None = None


@dataclass
class ModelConfig:
    adapter: str = "hf_vl"
    name: str = "Qwen2.5-VL-3B-Instruct"    # models/ 下的名字或绝对路径
    lora: str | None = None
    merge: bool = False
    attn: str = "sdpa"
    device: str = "cuda:0"
    dtype: str = "bfloat16"
    options: dict[str, Any] = field(default_factory=dict)


@dataclass
class ReadingConfig:
    adapter: str = "logits_letter"
    batch_size: int = 8
    max_new_tokens: int = 16                # 仅 generate 读法
    greedy: bool = True                     # 仅 generate 读法
    options: dict[str, Any] = field(default_factory=dict)


@dataclass
class ScoringConfig:
    adapter: str = "letter_match"
    options: dict[str, Any] = field(default_factory=dict)


@dataclass
class OutputConfig:
    dir: str = str(paths.RESULTS)
    register: bool = True                   # 写 results/registry.jsonl
    wandb_mode: str = "disabled"            # disabled | offline | online


@dataclass
class EvalConfig:
    run_id: str = "evalkit-run"
    group: str = "s1-baseline"
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    image: ImageConfig = field(default_factory=ImageConfig)
    prompt: PromptConfig = field(default_factory=PromptConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    reading: ReadingConfig = field(default_factory=ReadingConfig)
    scoring: ScoringConfig = field(default_factory=ScoringConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    # ---------------- 构造 ----------------
    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "EvalConfig":
        """按字段名构造；未知字段立即报错。"""
        sections = {f.name: f.type for f in dataclasses.fields(cls)}
        kwargs: dict[str, Any] = {}
        for key, value in raw.items():
            if key not in sections:
                raise ValueError(f"配置里有未知字段 {key!r}；可用：{sorted(sections)}")
            sub = _SECTION_TYPES.get(key)
            kwargs[key] = sub.from_dict(value) if sub and isinstance(value, dict) else value
        return cls(**kwargs)

    @classmethod
    def load(cls, path: str | Path) -> "EvalConfig":
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        cfg = cls.from_dict(raw)
        cfg._validate()
        return cfg

    def merge(self, **overrides: Any) -> "EvalConfig":
        """命令行覆盖：只支持顶层简单字段与各节的 adapter/limit 等。"""
        # 深一层复制各节：dataclasses.replace 是浅拷贝，直接改子配置会污染原对象
        cfg = dataclasses.replace(self, **{
            name: dataclasses.replace(getattr(self, name)) for name in _SECTION_TYPES
        })
        for key, value in overrides.items():
            if value is None:
                continue
            section, _, field_name = key.partition(".")
            if field_name:
                sub = getattr(cfg, section)
                if not hasattr(sub, field_name):
                    raise ValueError(f"配置项 {key!r} 不存在")
                setattr(sub, field_name, value)
            elif hasattr(cfg, key):
                setattr(cfg, key, value)
            else:
                raise ValueError(f"配置项 {key!r} 不存在")
        cfg._validate()
        return cfg

    def _validate(self) -> None:
        if self.image.mode not in ("real", "gray", "none"):
            raise ValueError(f"image.mode 只能是 real/gray/none，收到 {self.image.mode!r}")
        if self.dataset.adapter in ("mcq_jsonl", "mmmu_jsonl") and not self.dataset.path:
            self.dataset.path = str(paths.EVAL_MMMU)
        if self.reading.batch_size < 1:
            raise ValueError("reading.batch_size 必须 ≥ 1")

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


_SECTION_TYPES: dict[str, type] = {
    "dataset": DatasetConfig,
    "image": ImageConfig,
    "prompt": PromptConfig,
    "model": ModelConfig,
    "reading": ReadingConfig,
    "scoring": ScoringConfig,
    "output": OutputConfig,
}

# 让每个子配置也能 from_dict（用于嵌套构造）
for _name, _cls in _SECTION_TYPES.items():
    def _from_dict(cls, raw: dict[str, Any]) -> Any:
        known = {f.name for f in dataclasses.fields(cls)}
        for key in raw:
            if key not in known:
                raise ValueError(f"{cls.__name__} 有未知字段 {key!r}；可用：{sorted(known)}")
        return cls(**raw)
    _cls.from_dict = classmethod(_from_dict)
