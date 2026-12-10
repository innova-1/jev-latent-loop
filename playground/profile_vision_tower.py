#!/usr/bin/env python
"""定位 Qwen3-VL 视觉塔为什么慢（只读，不改数据）。

用合成图（随机像素，指定 H×W），只跑视觉塔，逐子模块带 cuda.synchronize 计时：
  patch_embed(Conv3d) / pos_embed 插值 / rot_pos_emb / blocks 合计 / merger+deepstack
并对 Conv3d 单独做 微基准（bf16/fp32 × cudnn 开/关），判断是不是卷积算法选择问题。
每个尺寸先预热 1 次、再计 3 次取中位数；同时记录"首次见到该形状"的耗时，区分
"每个新形状第一次慢（autotune/编译）"与"稳态就慢"。

用法: CUDA_VISIBLE_DEVICES=5 python -I playground/profile_vision_tower.py MODEL_DIR OUT_JSON
"""
import json
import statistics as st
import sys
import time

import torch
from transformers import AutoConfig, AutoModel


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def main():
    model_dir, out = sys.argv[1], sys.argv[2]
    cfg = AutoConfig.from_pretrained(model_dir, local_files_only=True)
    mt = cfg.model_type
    if mt.startswith("qwen3_vl"):
        from transformers import Qwen3VLForConditionalGeneration as M
    else:
        from transformers import Qwen2_5_VLForConditionalGeneration as M
    full = M.from_pretrained(model_dir, dtype=torch.bfloat16, device_map={"": 0},
                             attn_implementation="sdpa", local_files_only=True)
    vis = full.model.visual if hasattr(full, "model") and hasattr(full.model, "visual") else full.visual
    vis.eval()
    p = cfg.vision_config.patch_size
    tp = cfg.vision_config.temporal_patch_size
    m = cfg.vision_config.spatial_merge_size
    res = {"model": model_dir, "torch": torch.__version__, "cudnn": torch.backends.cudnn.version(),
           "attn_impl": getattr(vis.config, "_attn_implementation", None), "sizes": []}

    # 子模块计时 hook
    names = {"patch_embed": vis.patch_embed}
    for k in ("merger",):
        if hasattr(vis, k):
            names[k] = getattr(vis, k)
    acc = {}

    def mk(name):
        def pre(mod, i):
            acc.setdefault(name, [0.0, 0.0])[1] = sync()

        def post(mod, i, o):
            acc[name][0] += sync() - acc[name][1]
        return pre, post
    for n, mod in names.items():
        a, b = mk(n)
        mod.register_forward_pre_hook(a)
        mod.register_forward_hook(b)
    blk = vis.blocks
    a, b = mk("blocks_total")
    blk[0].register_forward_pre_hook(a)  # 第一块进入到最后一块退出
    blk[-1].register_forward_hook(b)
    acc_blk0 = {}
    # 单块计时（取第 0 块）
    blk[0].register_forward_pre_hook(lambda mod, i: acc_blk0.__setitem__("t", sync()))
    blk[0].register_forward_hook(lambda mod, i, o: acc_blk0.__setitem__("d", sync() - acc_blk0["t"]))

    for (h_tok, w_tok) in [(6, 6), (12, 12), (16, 16), (24, 24)]:   # merge 后 token 数 = h*w/ (m*m) 见下
        H, W = h_tok * m, w_tok * m                                  # patch 网格尺寸
        n_patch = H * W
        pix = torch.randn(n_patch, 3 * tp * p * p, device="cuda", dtype=torch.bfloat16)
        grid = torch.tensor([[1, H, W]], device="cuda")
        runs = []
        for it in range(4):
            acc.clear()
            t0 = sync()
            with torch.no_grad():
                vis(pix, grid_thw=grid)
            tot = sync() - t0
            runs.append({"total_ms": tot * 1e3, **{k: v[0] * 1e3 for k, v in acc.items()},
                         "block0_ms": acc_blk0.get("d", 0) * 1e3})
        steady = runs[1:]
        res["sizes"].append({
            "grid_patches": [H, W], "n_patches": n_patch, "tokens_after_merge": n_patch // (m * m),
            "first_call": runs[0],
            "steady_median": {k: st.median(r[k] for r in steady) for k in runs[0]},
        })
        print(res["sizes"][-1]["tokens_after_merge"], "tok | first", round(runs[0]["total_ms"]),
              "ms | steady", {k: round(v, 1) for k, v in res["sizes"][-1]["steady_median"].items()}, flush=True)

    # ---- Conv3d 微基准：patch embed 的卷积本身
    pe = vis.patch_embed.proj
    x = torch.randn(1024, pe.in_channels, tp, p, p, device="cuda")
    mb = {}
    for dtype in (torch.bfloat16, torch.float32):
        for cudnn in (True, False):
            conv = pe.to(dtype)
            xx = x.to(dtype)
            torch.backends.cudnn.enabled = cudnn
            ts = []
            for _ in range(4):
                t0 = sync()
                with torch.no_grad():
                    conv(xx)
                ts.append((sync() - t0) * 1e3)
            mb[f"{str(dtype).split('.')[-1]}_cudnn{int(cudnn)}"] = {"first_ms": ts[0], "steady_ms": st.median(ts[1:])}
            print("conv3d", list(mb)[-1], mb[list(mb)[-1]], flush=True)
    torch.backends.cudnn.enabled = True
    pe.to(torch.bfloat16)
    res["conv3d_microbench_1024patches"] = mb
    res["conv3d_params"] = {"kernel": list(pe.kernel_size), "in": pe.in_channels, "out": pe.out_channels}
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
