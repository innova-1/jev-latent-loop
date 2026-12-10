#!/usr/bin/env python
"""验证 Qwen3-VL patch_embed 的 Conv3d 慢路径与等价替代（只读，不改代码/环境）。

比较三种实现，同一输入、同一 patch 数：
  a) 原实现：Conv3d(bf16)
  b) 前向转 fp32 的 Conv3d（权重/输入 cast，输出 cast 回 bf16）
  c) reshape + Linear（数学等价，走 cuBLAS，不需要 cuDNN）
并检查 b/c 与原实现的数值一致性（bf16 下允许 1e-2 级误差）。
用法: CUDA_VISIBLE_DEVICES=5 python -I playground/bench_patch_embed.py
"""
import statistics as st
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig

MD = "/ssd/yanjc/models/Qwen3-VL-2B-Instruct"


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def bench(fn, n=5):
    fn()
    ts = []
    for _ in range(n):
        t0 = sync()
        fn()
        ts.append((sync() - t0) * 1e3)
    return st.median(ts)


cfg = AutoConfig.from_pretrained(MD, local_files_only=True)
vc = cfg.vision_config
p, tp, C, D = vc.patch_size, vc.temporal_patch_size, vc.in_channels, vc.hidden_size
conv = nn.Conv3d(C, D, kernel_size=[tp, p, p], stride=[tp, p, p], bias=True).cuda().to(torch.bfloat16)
Wlin = conv.weight.reshape(D, C * tp * p * p)          # (D, C*tp*p*p)
blin = conv.bias

for n_patch in (64, 256, 576):
    x = torch.randn(n_patch, C * tp * p * p, device="cuda", dtype=torch.bfloat16)
    conv_in = x.view(n_patch, C, tp, p, p)

    ref = conv(conv_in).view(n_patch, D)

    def orig():
        return conv(conv_in).view(n_patch, D)

    def fp32():
        return F.conv3d(conv_in.float(), conv.weight.float(), conv.bias.float(),
                        stride=(tp, p, p)).view(n_patch, D).to(torch.bfloat16)

    def lin():
        return F.linear(x, Wlin, blin)

    t = {"orig": bench(orig), "fp32": bench(fp32), "linear": bench(lin)}
    e = {"fp32": (fp32() - ref).abs().max().item(),
         "linear": (lin() - ref).abs().max().item()}
    print(f"patches={n_patch:4d}  ms: " + "  ".join(f"{k}={v:8.2f}" for k, v in t.items())
          + "  | max|Δ| vs orig: " + "  ".join(f"{k}={v:.4f}" for k, v in e.items()), flush=True)

print("conv weight", tuple(conv.weight.shape), "in_ch", C, "patch", p, "temporal", tp, flush=True)
print("cudnn", torch.backends.cudnn.version(), "torch", torch.__version__, flush=True)
