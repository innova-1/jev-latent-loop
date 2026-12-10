"""evalkit —— 可配置、可扩展的评测流水线。

最小用法：

    from jev.evalkit import EvalConfig, evaluate
    evaluate(EvalConfig.load("configs/eval/b2_logits.yaml"))

扩展：见 docs/evalkit.md 与 jev/evalkit/extensions/_template.py。
"""
from . import adapters  # noqa: F401  触发适配器注册
from .config import EvalConfig
from .registry import available, get, register
from .runner import Runner, evaluate
from .types import Option, Prediction, PromptParts, Sample

__all__ = ["EvalConfig", "Runner", "evaluate", "Sample", "Option", "PromptParts",
           "Prediction", "available", "get", "register"]
