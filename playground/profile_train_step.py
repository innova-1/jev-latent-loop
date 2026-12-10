#!/usr/bin/env python
"""T0：训练步耗时剖析（只读；不写数据，不改旧脚本）。

复用 scripts/train_lora.py 的 collate/letter_ids（importlib 按路径载入，旧脚本保持冻结），
但所有计时都带 cuda.synchronize()——旧脚本的 [time] 行没有同步，前向会被算进反向。

测量（每个 microbatch，中位数/均值）：
  collate_cache   处理器 + tokenize，图片已预解码
  collate_disk    同上但从磁盘读图+解码（对比"预解码是否重要"）
  h2d / fwd / bwd 搬运、前向（含 loss）、反向（梯度检查点开）
  vision_in_fwd   视觉塔在前向里占的时间（forward hook）
并报 seq 长度、图像 token 数、峰值显存。

用法: CUDA_VISIBLE_DEVICES=5 python -I playground/profile_train_step.py MODEL_DIR OUT_JSON [--n 12] [--bs 1]
"""
import argparse
import importlib.util
import json
import os
import statistics as st
import sys
import time

import torch
import torch.nn.functional as F

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "train_lora.py")


def load_old():
    spec = importlib.util.spec_from_file_location("old_train_lora", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--limit", type=int, default=64)
    ap.add_argument("--max-img-tokens", type=int, default=512)
    a = ap.parse_args()

    old = load_old()
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoProcessor

    dev = torch.device("cuda", 0)
    cfg = AutoConfig.from_pretrained(a.model, local_files_only=True)
    proc = AutoProcessor.from_pretrained(a.model, local_files_only=True)
    tok = proc.tokenizer
    tok.padding_side = "left"
    if getattr(cfg, "model_type", "").startswith("qwen3_vl"):
        from transformers import Qwen3VLForConditionalGeneration as M
    else:
        from transformers import Qwen2_5_VLForConditionalGeneration as M
    model = M.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": 0},
                              attn_implementation="sdpa", local_files_only=True)
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.train()
    lid, _ = old.letter_ids(tok)

    ds = old.MCQDataset(f"{old.OUT}/jsonl/train_mmmu_test.jsonl", "sft", 0, a.limit,
                        preload=True, max_img_tokens=a.max_img_tokens)

    # 视觉塔 hook：只在 fwd 阶段计时
    vis = [m for n, m in model.named_modules() if n.endswith(".visual") or n == "visual"]
    vt = {"t0": 0.0, "acc": 0.0, "on": False}
    if vis:
        vis[0].register_forward_pre_hook(lambda m, i: vt.update(t0=sync()) if vt["on"] else None)
        vis[0].register_forward_hook(lambda m, i, o: vt.update(acc=vt["acc"] + sync() - vt["t0"]) if vt["on"] else None)

    # 只取带图样本（MMMU 全是带图题）
    idx = [i for i, r in enumerate(ds.rows) if r.get("image")][: a.n * a.bs]
    params = [p for p in model.parameters() if p.requires_grad]
    rows = []
    for k in range(0, len(idx) - a.bs + 1, a.bs):
        mini = [(i, ds.rows[i]) for i in idx[k:k + a.bs]]
        t0 = sync()
        old.collate(mini, proc, lid, "sft", 0, a.max_img_tokens, img_cache=ds.imgs)
        t1 = sync()
        old.collate(mini, proc, lid, "sft", 0, a.max_img_tokens, img_cache=None)
        t2 = sync()
        inp, labels = old.collate(mini, proc, lid, "sft", 0, a.max_img_tokens, img_cache=ds.imgs)
        t3 = sync()
        inp = {kk: v.to(dev) if torch.is_tensor(v) else v for kk, v in inp.items()}
        labels = labels.to(dev)
        t4 = sync()
        vt["acc"], vt["on"] = 0.0, True
        logits = model(**inp).logits[:, -1, :]
        loss = F.cross_entropy(logits.float(), labels, ignore_index=-100)
        t5 = sync()
        vt["on"] = False
        loss.backward()
        t6 = sync()
        for p in params:
            p.grad = None
        grid = inp.get("image_grid_thw")
        rows.append({
            "collate_cache_ms": (t1 - t0) * 1e3, "collate_disk_ms": (t2 - t1) * 1e3,
            "h2d_ms": (t4 - t3) * 1e3, "fwd_ms": (t5 - t4) * 1e3, "bwd_ms": (t6 - t5) * 1e3,
            "vision_in_fwd_ms": vt["acc"] * 1e3, "seq": int(inp["input_ids"].shape[1]),
            "img_tokens": int(grid.prod(-1).sum().item() // 4) if grid is not None else 0,
            "loss": float(loss.item()),
        })
        print(k // a.bs, {kk: round(v, 1) for kk, v in rows[-1].items()}, flush=True)

    warm = rows[2:] if len(rows) > 4 else rows  # 前 2 个含 cudnn/kernel 预热
    summ = {kk: {"median": st.median(r[kk] for r in warm), "mean": st.mean(r[kk] for r in warm)}
            for kk in rows[0]}
    out = {"model": a.model, "bs": a.bs, "n_total": len(rows), "n_used": len(warm),
           "peak_mem_gib": torch.cuda.max_memory_allocated() / 2**30, "summary": summ, "rows": rows,
           "gpu_note": "CUDA_VISIBLE_DEVICES=" + os.environ.get("CUDA_VISIBLE_DEVICES", "?") + "；他人可能同卡占用，数字含干扰"}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print("SUMMARY", json.dumps({k: round(v["median"], 1) for k, v in summ.items()}), "peak GiB", round(out["peak_mem_gib"], 1))


if __name__ == "__main__":
    sys.exit(main())
