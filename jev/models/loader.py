"""loader.py —— 按 model_type 载入底座 / processor / LoRA adapter。"""
from __future__ import annotations
import torch
from transformers import AutoConfig, AutoProcessor

from .. import paths


def model_type(path: str) -> str:
    return getattr(AutoConfig.from_pretrained(path, local_files_only=True), "model_type", "")


def model_class(path: str):
    mt = model_type(path)
    if mt.startswith("qwen3_vl"):
        from transformers import Qwen3VLForConditionalGeneration as M
    elif mt.startswith("qwen2_5_vl"):
        from transformers import Qwen2_5_VLForConditionalGeneration as M
    elif mt.startswith("gemma3"):
        from transformers import Gemma3ForConditionalGeneration as M
    else:
        raise ValueError(f"暂不支持的 model_type={mt!r}（{path}）")
    return M


def load_processor(path: str):
    proc = AutoProcessor.from_pretrained(path, local_files_only=True)
    proc.tokenizer.padding_side = "left"      # 答案位置在最后一个 token，必须左 padding
    return proc


def load_model(path: str, adapter: str | None = None, device: str | int = "cuda:0",
               dtype=torch.bfloat16, attn: str = "sdpa", merge: bool = False):
    """载入底座，可选挂 LoRA adapter（merge=True 时合并权重，推理更快、可与 vLLM 对齐）。"""
    path = paths.model_path(path)
    M = model_class(path)
    model = M.from_pretrained(path, dtype=dtype, device_map={"": device},
                              attn_implementation=attn, local_files_only=True)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
        if merge:
            model = model.merge_and_unload()
    model.eval()
    return model
