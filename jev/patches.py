"""jev.patches —— 运行时补丁，不改 site-packages。

目前只有一个：Qwen3-VL 的视觉 patch 嵌入。

背景（docs/decisions.md ADR-0xx）：Qwen3-VL 把 patch 嵌入写成 Conv3d(核 2×16×16,
stride=核)。在 bf16 下 cuDNN 对这个形状挑不到快速算法，前向慢到每个视觉 token
约 32 ms，比 Qwen2.5-VL 慢 40 倍以上，训练和推理都受影响。

该卷积 stride == kernel、无重叠、无 padding，数学上严格等于一次矩阵乘：
    out (N, D) = x (N, C*T*H*W) @ W.reshape(D, C*T*H*W)ᵀ + bias
因此把 forward 换成 F.linear 即可走 cuBLAS，实测快 1,700–34,000 倍，
数值差异只有累加顺序造成的 1 个 bf16 ulp。

用法：
    from jev import patches
    patches.apply_qwen3vl_patch_embed()
    model = Qwen3VLForConditionalGeneration.from_pretrained(...)
必须在载入模型之后、前向之前调用（patch 类方法，对已实例化的模型同样生效）。
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

_APPLIED = False


def _linear_equivalent_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """Conv3d(stride=kernel) 的等价矩阵乘实现，权重与 bias 直接复用原模块的。"""
    weight = self.proj.weight                      # (D, C, T, H, W)
    bias = self.proj.bias
    dtype = weight.dtype
    # 输入按 (C, T, H, W) 展平，与权重的内存顺序一致；reshape 处理非连续输入
    flat = hidden_states.reshape(-1, weight[0].numel()).to(dtype=dtype)
    return F.linear(flat, weight.reshape(weight.shape[0], -1), bias)


def apply_qwen3vl_patch_embed(force: bool = False) -> bool:
    """把 Qwen3-VL 的 VisualPatchEmbed.forward 换成矩阵乘版本。

    返回 True 表示已生效。重复调用是幂等的；force=True 时重新应用。
    """
    global _APPLIED
    if _APPLIED and not force:
        return True
    try:
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionPatchEmbed
    except Exception:
        return False
    Qwen3VLVisionPatchEmbed.forward = _linear_equivalent_forward
    _APPLIED = True
    return True


def is_applied() -> bool:
    return _APPLIED
