#!/usr/bin/env python
"""update_inventory.py —— 重新生成 CLAUDE.md 中 /ssd/yanjc 清单段（标记块内替换）。

只读 /ssd/yanjc；只改 CLAUDE.md 的 <!-- SSD-INVENTORY:BEGIN --> ... <!-- SSD-INVENTORY:END --> 之间。
标记缺失则报错退出，不改文件。写入用临时文件 + 原子替换。
"""
import os, subprocess, sys, time
from importlib import metadata
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from jev import paths  # noqa: E402

CLAUDE = REPO / "CLAUDE.md"
BEGIN, END = "<!-- SSD-INVENTORY:BEGIN -->", "<!-- SSD-INVENTORY:END -->"
R = paths.ROOT


def du(p) -> str:
    try:
        out = subprocess.run(["du", "-sh", str(p)], capture_output=True, text=True, timeout=180)
        return out.stdout.split()[0] if out.stdout else "?"
    except Exception:
        return "?"


def nlines(p) -> str:
    try:
        with open(p, "rb") as f:
            return f"{sum(1 for _ in f):,}"
    except Exception:
        return "?"


def count(p, pat="*") -> int:
    return sum(1 for _ in Path(p).glob(pat)) if Path(p).exists() else 0


def real_size_dirs(p):
    return [c for c in sorted(Path(p).iterdir()) if c.is_dir() and not c.is_symlink()]


def build() -> str:
    L = []
    a = L.append
    a(f"_生成于 {time.strftime('%Y-%m-%d %H:%M')}，由 `tools/update_inventory.sh` 生成，勿手改本段。_\n")
    a("| 路径 | 内容 | 大小 / 备注 |")
    a("|---|---|---|")
    a(f"| `Data/awlt/raw` | 官方 parquet（MMMU、MMLU、ScienceQA、ChartQA、AI2D、TextVQA、DocVQA） | {du(paths.RAW)} |")
    a(f"| `Data/awlt/images` | 解出的 PNG：{', '.join(c.name for c in real_size_dirs(paths.IMAGES))} | {du(paths.IMAGES)} |")
    j = paths.JSONL
    a(f"| `Data/awlt/jsonl/eval_mmmu.jsonl` | **主评测集**，MMMU validation MCQ，绝不进训练 | {nlines(j/'eval_mmmu.jsonl')} 条 |")
    a(f"| `Data/awlt/jsonl/train_mmmu_test.jsonl` | 阶段 2 默认训练集，MMMU test MCQ | {nlines(j/'train_mmmu_test.jsonl')} 条 |")
    a(f"| `Data/awlt/jsonl/train.jsonl` | mmlu / scienceqa / chartqa_full 混合训练集（**未经确认不得用于 E1**） | {nlines(j/'train.jsonl')} 条 |")
    a(f"| `Data/awlt/jsonl/eval.jsonl` | 旧混合评测集，仅冒烟 | {nlines(j/'eval.jsonl')} 条 |")
    a(f"| `Data/awlt/jsonl/*.bak-*`、`jsonl_backup_*` | 历史备份，**不动** | {count(j, '*.bak-*')} 个 bak；jsonl 目录共 {du(j)} |")
    a("| `models/`（软链） | " + "、".join(c.name for c in sorted(paths.MODELS.iterdir()) if c.is_symlink()) + " | 指向 `/ssd/common/LLMs/` |")
    for c in real_size_dirs(paths.MODELS):
        empty = not any(c.iterdir())
        note = "冒烟遗留" if c.name.startswith("_smoke") else ""
        size = "**空目录**" if empty else du(c)
        a(f"| `models/{c.name}/` | 本地目录 | {size} {note} |".replace("  |", " |"))
    reg = paths.REGISTRY
    reg_s = f"{nlines(reg)} 行" if reg.exists() else "尚未创建"
    a(f"| `results/awlt/` | 评测结果 jsonl {count(paths.RESULTS, '*.jsonl')} 个；`registry.jsonl` {reg_s} | {du(paths.RESULTS)} |")
    a(f"| `log/awlt/` | 日志 {count(paths.LOGS, '*.log')} 份；`wandb/` {'已建' if paths.WANDB_DIR.exists() else '尚未创建'} | {du(paths.LOGS)} |")
    a(f"| `tmp/` | {', '.join(c.name for c in real_size_dirs(R/'tmp'))} | {du(R/'tmp')} |")
    vers = []
    for pkg in ("torch", "transformers", "vllm", "peft", "wandb", "pytest"):
        try:
            vers.append(f"{pkg} {metadata.version(pkg)}")
        except Exception:
            vers.append(f"{pkg} 未装")
    a(f"| `anaconda3/envs/awlt` | `{paths.DEFAULT_PYTHON}`；{'，'.join(vers)} | 解释器 {sys.version.split()[0]} |")
    a("| `hf_cache`、`pip_cache`、`pip_tmp`、`Software`、`project/awlt`、`envs` | 缓存与预留目录 | 基本为空 |")
    return "\n".join(L)


def main():
    text = CLAUDE.read_text(encoding="utf-8")
    if BEGIN not in text or END not in text or text.index(BEGIN) > text.index(END):
        sys.exit("CLAUDE.md 缺少或错序 SSD-INVENTORY 标记，未改动")
    head, rest = text.split(BEGIN, 1)
    _, tail = rest.split(END, 1)
    new = f"{head}{BEGIN}\n{build()}\n{END}{tail}"
    tmp = CLAUDE.with_suffix(".md.tmp")
    tmp.write_text(new, encoding="utf-8")
    os.replace(tmp, CLAUDE)
    print(f"已更新 {CLAUDE}（标记块外内容未动）")


if __name__ == "__main__":
    main()
