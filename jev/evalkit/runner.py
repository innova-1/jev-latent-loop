"""evalkit.runner —— 统一流水线。所有评测都走这一条路径。

    1. dataset 适配器        load()          → list[Sample]
    2. image 策略            load()          → 每题 PIL 图列表
    3. model 适配器          load_processor() → processor（题面渲染需要 chat template）
    4. prompt 构造           build()         → list[PromptParts]
    5. model 适配器          load_model()    → model
    6. reading 读法          run()           → list[Prediction]
    7. scoring 判定          score()         → ok（统一出口，生成式读法的解析也在这里）
    8. report                summarize()+write_outputs()

每一步的具体实现由 CONFIG 的 adapter 名决定（见 registry.py）。
流水线本身不含任何数据集、模型或题面特定代码——这是"各步骤统一"的含义。
"""
from __future__ import annotations

import time

from .adapters.prompts import PromptBuilder, make_spec
from .config import EvalConfig
from .images import ImagePolicy
from .registry import get
from .report import summarize, write_outputs
from .types import Prediction, PromptParts, Sample


class Runner:
    def __init__(self, cfg: EvalConfig):
        self.cfg = cfg
        self.samples: list[Sample] = []
        self.images: list[list] = []
        self.parts: list[PromptParts] = []
        self.processor = None
        self.model = None
        self.adapter = None

    # ---------------- 第 1、2 步：数据与图像 ----------------
    def load_samples(self) -> None:
        if self.samples:
            return
        cfg = self.cfg
        self.samples = get("dataset", cfg.dataset.adapter)()(cfg.dataset)
        if not self.samples:
            raise RuntimeError("数据集为空：检查 dataset.path / dataset.filter")
        policy = ImagePolicy(cfg.image.mode, cfg.image.max_tokens)
        self.images = [policy.load(s.images) for s in self.samples]

    # ---------------- 第 3 步：processor ----------------
    def load_processor(self) -> None:
        if self.processor is not None:
            return
        self.adapter = get("model", self.cfg.model.adapter)()
        self.processor = self.adapter.load_processor(self.adapter.resolve_path(self.cfg.model))

    # ---------------- 第 4 步：题面 ----------------
    def build_prompts(self) -> None:
        if self.parts:
            return
        self.load_samples()
        self.load_processor()
        builder = PromptBuilder(make_spec(self.cfg.prompt), system=self.cfg.prompt.system)
        self.parts = [
            builder.build(s, self.processor, with_image=bool(imgs))
            for s, imgs in zip(self.samples, self.images)
        ]

    def describe_prompt(self, index: int = 0) -> str:
        """--show-prompt：把第 index 道题的题面构成完整打出来。"""
        self.build_prompts()
        s = self.samples[index]
        return "\n".join([
            f"样本 id = {s.id}",
            f"gold    = {s.answer}",
            f"图片    = {s.images}",
            self.parts[index].describe(),
        ])

    # ---------------- 第 5 步：模型 ----------------
    def load_model(self) -> None:
        if self.model is not None:
            return
        self.load_processor()
        self.model = self.adapter.load_model(
            self.adapter.resolve_path(self.cfg.model), self.cfg.model
        )

    # ---------------- 第 6~8 步：读法 → 判定 → 报告 ----------------
    def run(self) -> tuple[list[Prediction], dict]:
        self.build_prompts()
        self.load_model()
        cfg = self.cfg

        reading = get("reading", cfg.reading.adapter)()
        scorer = get("scoring", cfg.scoring.adapter)(**cfg.scoring.options)
        bs = cfg.reading.batch_size
        batches = [
            list(zip(self.samples[i:i + bs], self.parts[i:i + bs], self.images[i:i + bs]))
            for i in range(0, len(self.samples), bs)
        ]

        t0 = time.time()
        preds = reading.run(
            model=self.model, processor=self.processor, adapter=self.adapter, scorer=scorer,
            batches=batches,
            cfg={"max_new_tokens": cfg.reading.max_new_tokens,
                 "greedy": cfg.reading.greedy, **cfg.reading.options},
        )
        # ok 一律由 scoring 步骤决定，各读法不各自实现判定
        for p in preds:
            p.ok = scorer.score(p.pred, p.gold)
        elapsed = time.time() - t0

        summary = summarize(preds, self.samples, cfg)
        summary["elapsed_s"] = round(elapsed, 1)
        summary["ms_per_sample"] = round(elapsed / max(1, len(preds)) * 1000, 1)
        return preds, summary


def evaluate(cfg: EvalConfig) -> dict:
    """入口：跑完并写结果，返回摘要。"""
    runner = Runner(cfg)
    preds, summary = runner.run()
    write_outputs(preds, summary, cfg)
    return summary
