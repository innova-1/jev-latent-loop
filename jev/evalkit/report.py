"""evalkit.report —— 统计与落盘。字段与旧脚本保持兼容，便于历史结果直接对比。

输出（output.dir 下）：
    <run_id>.jsonl        逐样本结果：id / pred / gold / ok / probs / margin / letter_mass
    <run_id>.meta.json    运行配置、摘要、评测集指纹
    registry.jsonl        追加一行（output.register=true 时）
"""
from __future__ import annotations

import json
from pathlib import Path

from .. import paths, stats, tracking
from .config import EvalConfig
from .types import Prediction, Sample


def summarize(preds: list[Prediction], samples: list[Sample], cfg: EvalConfig) -> dict:
    ok = [p.ok for p in preds]
    acc, lo, hi = stats.acc_ci(ok)
    rows = [p.to_row() for p in preds]
    by_subject = stats.by_group(rows, "subject") if all("subject" in r for r in rows) else {}
    return {
        "run_id": cfg.run_id,
        "group": cfg.group,
        "n": len(ok),
        "acc": acc,
        "ci": [lo, hi],
        "reading": cfg.reading.adapter,
        "prompt_style": cfg.prompt.style,
        "model": cfg.model.name,
        "lora": cfg.model.lora,
        "dataset": cfg.dataset.path,
        "by_subject": {k: {"n": n, "acc": a} for k, (n, a) in by_subject.items()},
    }


def write_outputs(preds: list[Prediction], summary: dict, cfg: EvalConfig) -> None:
    out_dir = Path(cfg.output.dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{cfg.run_id}.jsonl"

    tmp = out_path.with_suffix(".jsonl.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for p in preds:
            f.write(json.dumps(p.to_row(), ensure_ascii=False) + "\n")
    tmp.replace(out_path)          # 原子替换，避免半截文件

    meta = dict(summary)
    meta["config"] = cfg.to_dict()
    if cfg.dataset.path and Path(cfg.dataset.path).exists():
        meta["eval_sha1"] = tracking.file_sha1(cfg.dataset.path)
    (out_dir / f"{cfg.run_id}.meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    if cfg.output.register:
        tracking.append_registry({
            "run_id": cfg.run_id, "stage": cfg.group, "reading": cfg.reading.adapter,
            "model": cfg.model.name, "adapter": cfg.model.lora,
            "prompt_style": cfg.prompt.style, "max_img_tokens": cfg.image.max_tokens,
            "image_mode": cfg.image.mode, "shuffle_seed": cfg.dataset.shuffle_seed,
            "n": summary["n"], "acc": summary["acc"], "ci": summary["ci"],
            "result": str(out_path), "eval_sha1": meta.get("eval_sha1"),
        })

    print(f"\n=== {cfg.run_id} ===")
    print(f"acc={summary['acc']:.4f}  95%CI=[{summary['ci'][0]:.4f},{summary['ci'][1]:.4f}]  "
          f"n={summary['n']}  {summary.get('ms_per_sample', 0):.0f} ms/条")
    print(f"结果写入 {out_path}")
