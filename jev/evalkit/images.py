"""evalkit.images —— 图像预处理，训练与评测共用同一口径。

    mode=real   原图（按 max_tokens 等比缩小）
    mode=gray   同尺寸纯灰图（保持视觉 token 数，做"视觉必要性"反事实）
    mode=none   不给图

max_tokens=0 表示不缩放（原图）。换算：max_pixels = max_tokens × 28 × 28。
"""
from __future__ import annotations

from PIL import Image

from .. import paths
from ..data import fit_pixels

PIXEL_UNIT = 28 * 28


def max_pixels_from_tokens(n_tokens: int) -> int | None:
    return int(n_tokens) * PIXEL_UNIT if n_tokens else None


class ImagePolicy:
    def __init__(self, mode: str = "real", max_tokens: int = 512):
        if mode not in ("real", "gray", "none"):
            raise ValueError(f"image.mode 只能是 real/gray/none，收到 {mode!r}")
        self.mode = mode
        self.max_pixels = max_pixels_from_tokens(max_tokens)

    def load(self, rel_paths: list[str]) -> list[Image.Image]:
        """按顺序载入一张题的所有图；mode=none 或文件缺失时返回空列表。"""
        if self.mode == "none" or not rel_paths:
            return []
        out: list[Image.Image] = []
        for p in rel_paths:
            try:
                im = Image.open(paths.DATA / p).convert("RGB")
            except Exception as e:      # 图片缺失不应中断整个评测
                print(f"[warn] 读图失败 {p}: {e}", flush=True)
                continue
            im = fit_pixels(im, self.max_pixels)
            out.append(Image.new("RGB", im.size, (127, 127, 127)) if self.mode == "gray" else im)
        return out
