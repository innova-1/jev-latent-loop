"""paths.py —— 全部路径的唯一来源。其余模块一律从这里取，不再各自拼 /ssd/yanjc。"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("AWT_ROOT", "/ssd/yanjc"))

DATA = ROOT / "Data" / "awlt"
JSONL = DATA / "jsonl"
IMAGES = DATA / "images"
RAW = DATA / "raw"
MODELS = ROOT / "models"
RESULTS = ROOT / "results" / "awlt"
LOGS = ROOT / "log" / "awlt"
WANDB_DIR = LOGS / "wandb"
REGISTRY = RESULTS / "registry.jsonl"

EVAL_MMMU = JSONL / "eval_mmmu.jsonl"            # 主评测集：MMMU validation，816 条，绝不进训练
TRAIN_MMMU_TEST = JSONL / "train_mmmu_test.jsonl"  # 阶段 2 默认训练集：MMMU test，9,511 条

DEFAULT_PYTHON = ROOT / "anaconda3" / "envs" / "awlt" / "bin" / "python"


def model_path(name: str) -> str:
    """`Qwen2.5-VL-3B-Instruct` -> /ssd/yanjc/models/Qwen2.5-VL-3B-Instruct；已是绝对路径则原样返回。"""
    return name if os.path.isabs(name) else str(MODELS / name)


def ckpt_dir(run_id: str) -> Path:
    return MODELS / f"ckpt_{run_id}"
