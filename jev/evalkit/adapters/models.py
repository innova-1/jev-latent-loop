"""evalkit.adapters.models —— 模型适配器：PromptParts → logits / 生成文本。

一个模型家族与默认实现不同的地方，全都收在下面这几个"预留钩子"里；
新增模型时继承 ModelAdapter 并只覆盖需要改的钩子，流水线其余部分不动：

    load_processor(path)                        载入 processor / tokenizer
    load_model(path, cfg)                       载入权重（可挂 LoRA）
    customize_messages(messages, sample)        改图像占位符 / 插入特殊 token
    prepare_inputs(processor, texts, images)    图像如何送进 processor（像素上限等）
    forward_logits(model, inputs)               取答案位置的 logits
    letter_forms(tokenizer, labels)             字母 token 的所有单 token 形式

已内置：
    hf_vl   HuggingFace 视觉语言模型（Qwen2.5-VL / Qwen3-VL / Gemma3），左 padding

新增一个模型（示例见 jev/evalkit/extensions/model_template.py）：

    @register("model", "my_model")
    class MyAdapter(HfVlAdapter):
        def letter_forms(self, tok, labels):
            ...   # 该模型的字母词表不同
"""
from __future__ import annotations

import torch
from transformers import AutoProcessor

from ... import patches, paths
from ...models import loader
from ..config import ModelConfig
from ..registry import register
from ..types import Sample

_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


class ModelAdapter:
    """模型适配器基类。默认实现面向标准 HF 图像-文本模型。"""

    name = "base"

    # ---------------- 载入 ----------------
    def load_processor(self, path: str):
        proc = AutoProcessor.from_pretrained(path, local_files_only=True)
        # 答案位置在最后一个 token：必须左 padding，否则 batch 内短样本的末位不是答案位置
        proc.tokenizer.padding_side = "left"
        return proc

    def load_model(self, path: str, cfg: ModelConfig):
        # Qwen3-VL 的视觉 patch 嵌入在 bf16 下走极慢的 Conv3d 路径，换成等价矩阵乘
        if loader.model_type(path).startswith("qwen3_vl"):
            patches.apply_qwen3vl_patch_embed()
        return loader.load_model(
            path, cfg.lora, cfg.device, _DTYPES.get(cfg.dtype, torch.bfloat16), cfg.attn, cfg.merge
        )

    def resolve_path(self, cfg: ModelConfig) -> str:
        return paths.model_path(cfg.name)

    # ---------------- 预留钩子 ----------------
    def customize_messages(self, messages: list[dict], sample: Sample) -> list[dict]:
        """默认不改。模型需要非标准图像标记（如 <image>、<|vision_start|>）时在此改写。"""
        return messages

    def prepare_inputs(self, processor, texts: list[str], images: list):
        """文本 + PIL 图 → processor 输出。多图时 images 按题内顺序展平。"""
        return processor(text=texts, images=images or None, return_tensors="pt", padding=True)

    def move(self, inputs, device):
        return {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}

    def forward_logits(self, model, inputs):
        """返回 [batch, vocab]，取序列最后一个位置。"""
        try:
            return model(**inputs, logits_to_keep=1).logits[:, -1, :]
        except TypeError:      # 老版本 transformers 不支持 logits_to_keep
            return model(**inputs).logits[:, -1, :]

    def letter_forms(self, tokenizer, labels: list[str]) -> dict[str, list[int]]:
        """每个字母的所有单 token 形式。

        带前导空格的 " A" 与裸 "A" 都收；两者在答案位置都可能出现，
        评测时对它们做 logsumexp，训练目标取其中第一个（带空格）。
        """
        forms: dict[str, list[int]] = {}
        for label in labels:
            got = []
            for cand in (" " + label, label):
                ids = tokenizer.encode(cand, add_special_tokens=False)
                if len(ids) == 1 and ids[0] not in got:
                    got.append(ids[0])
            forms[label] = got
        return forms

    def generate(self, model, processor, inputs, max_new_tokens: int, greedy: bool) -> list[str]:
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=not greedy,
                temperature=None if greedy else 0.7,
                top_p=None if greedy else 0.8,
                top_k=None if greedy else 20,
            )
        prompt_len = inputs["input_ids"].shape[1]
        return processor.batch_decode(out[:, prompt_len:], skip_special_tokens=True)


@register("model", "hf_vl")
class HfVlAdapter(ModelAdapter):
    """HuggingFace 视觉语言模型（Qwen2.5-VL-3B-Instruct 等）。"""

    name = "hf_vl"
