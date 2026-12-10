#!/usr/bin/env python
"""smoke_test.py —— 底座前向体检：字母 token、显存、P/D/C 四段耗时。

用法：
  python smoke_test.py --model /ssd/yanjc/models/Qwen2.5-VL-3B-Instruct
  python smoke_test.py --model ... --image /path/to.png   # 带图，测视觉编码耗时

产出：直接打印一张表，可贴回文档。
"""
import argparse, json, os, statistics, sys, time

import torch
from PIL import Image
from transformers import AutoProcessor

def now():
    return time.perf_counter()

def timed(fn, warmup=3, iters=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = now(); fn(); torch.cuda.synchronize(); ts.append((now() - t0) * 1000)
    return statistics.median(ts), min(ts), max(ts)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/ssd/yanjc/models/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--image", default=None)
    ap.add_argument("--n-options", type=int, default=4)
    ap.add_argument("--max-img-tokens", type=int, default=512)
    args = ap.parse_args()

    if not os.path.isdir(args.model):
        sys.exit(f"模型目录不存在: {args.model}")

    from transformers import Qwen2_5_VLForConditionalGeneration
    torch.manual_seed(0)

    print(f"[1/5] 加载 processor/model: {args.model}")
    t0 = now()
    proc = AutoProcessor.from_pretrained(args.model, max_pixels=args.max_img_tokens * 28 * 28)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map={"": 0},
        attn_implementation="sdpa", local_files_only=True,
    ).eval()
    print(f"      加载耗时 {now()-t0:.1f}s, 参数 {sum(p.numel() for p in model.parameters())/1e9:.2f}B")

    # ---- 字母 token 检查 ----
    print("[2/5] 字母 token 检查（ĠA..ĠX）")
    letters = [chr(ord('A') + i) for i in range(24)]
    ids = {}
    for L in letters[: args.n_options]:
        for cand in (f" {L}", L):
            enc = proc.tokenizer.encode(cand, add_special_tokens=False)
            if len(enc) == 1:
                ids[L] = enc[0]; break
        else:
            sys.exit(f"字母 {L} 不是单 token")
    print(f"      {args.n_options} 个字母均为单 token，id 范围 {min(ids.values())}..{max(ids.values())}")

    # ---- 造样本 ----
    opts = "\n".join(f"{L}. option_{L}" for L in letters[: args.n_options])
    msgs = [{"role": "system", "content": [{"type": "text", "text": "You are a decision model. Answer with one letter."}]},
            {"role": "user", "content": [{"type": "text", "text": f"Question: pick one.\nOptions:\n{opts}\n\nAnswer:"}]}]
    images = None
    if args.image:
        img = Image.open(args.image).convert("RGB")
        msgs[1]["content"].insert(0, {"type": "image"})
        images = [img]
        print(f"      图像 {img.size}")

    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = proc(text=[text], images=images, return_tensors="pt").to(0)
    n_tok = inp["input_ids"].shape[1]
    n_img = int((inp["input_ids"] == model.config.image_token_id).sum()) if images else 0
    print(f"      序列 {n_tok} token（其中图像 {n_img}）")

    # ---- 记忆 ----
    torch.cuda.reset_peak_memory_stats()
    print(f"      权重常驻 {torch.cuda.memory_allocated()/2**30:.2f} GiB")

    # ---- prefill：字母 logit ----
    print("[3/5] prefill 计时（P）")
    with torch.inference_mode():
        p_med, p_min, p_max = timed(lambda: model(**inp).logits)
    logits = model(**inp).logits[0, -1]
    prob = torch.softmax(logits[list(ids.values())].float(), -1)
    print(f"      P = {p_med:.1f} ms  (min {p_min:.1f} / max {p_max:.1f})")
    print(f"      候选分布 {[f'{p:.3f}' for p in prob.tolist()]}  (和={prob.sum():.3f})")

    # ---- decode：单步增量（D）----
    print("[4/5] 单步 decode 计时（D）")
    with torch.inference_mode():
        out = model(**inp, use_cache=True)
        cache = out.past_key_values
        nxt = torch.tensor([[ids[letters[0]]]], device=0)

        def one_step():
            model(input_ids=nxt, past_key_values=cache, use_cache=True)
        d_med, d_min, d_max = timed(one_step, warmup=3, iters=10)
    print(f"      D = {d_med:.1f} ms  (min {d_min:.1f} / max {d_max:.1f})")

    # ---- 视觉编码占比（带图时）----
    if images:
        print("[5/5] 视觉塔单独计时")
        with torch.inference_mode():
            v = model.visual
            px = inp["pixel_values"].to(0, dtype=torch.bfloat16)
            grid = inp["image_grid_thw"]
            v_med, _, _ = timed(lambda: v(px, grid_thw=grid), warmup=2, iters=5)
        print(f"      V = {v_med:.1f} ms（占 P 的 {v_med/p_med*100:.0f}%）")
    else:
        print("[5/5] 无图，跳过视觉塔计时")

    print(f"      峰值显存 {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")
    print("\n=== 贴回文档的一行 ===")
    print(json.dumps({"model": os.path.basename(args.model), "seq": n_tok, "img_tok": n_img,
                      "P_ms": round(p_med, 1), "D_ms": round(d_med, 1),
                      "ratio_P_D": round(p_med / d_med, 1),
                      "peak_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 2)},
                     ensure_ascii=False))

if __name__ == "__main__":
    main()
