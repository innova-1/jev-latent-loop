#!/usr/bin/env python
"""eval_baseline.py —— E0：原生模型基线（不训练）

两种读答案方式：
  logits  : prefill 一次，取末位 lm_head 在 ĠA..ĠX 上的 argmax（决策模型真实用法）
  nexttok : generate(max_new_tokens=1)，读生成的字母（常规 VLM 评测法）

产出 $AWT_ROOT/results/<tag>_<mode>.jsonl（逐样本）+ 控制台汇总表。

用法：
  python eval_baseline.py --limit 800 --modes logits nexttok     # 快速冒烟
  python eval_baseline.py --eval /ssd/yanjc/Data/awlt/jsonl/eval.jsonl   # 全量
"""
import argparse, json, os, statistics, sys, time
from collections import defaultdict

import torch
from PIL import Image

ROOT = os.environ.get("AWT_ROOT", "/ssd/yanjc")
OUT = f"{ROOT}/Data/awlt"
RES = f"{ROOT}/results/awlt"
MODEL = f"{ROOT}/models/Qwen2.5-VL-3B-Instruct"
LETTERS = [chr(ord("A") + i) for i in range(24)]


def build_prompt(rec, style="official"):
    """题面。不改官方题目文字，只加格式。

    style="official" —— 严格照 Qwen3-VL 技术报告附录 B.1 的 MMMU prompt：
        <image> Question: {question} Options: {options} Please select the correct answer from the options above.
    style="decision" —— 决策式（system + "Answer:"），用于后续 SFT / PPLT / AWLT 对照
    """
    opts = "\n".join(f"{o['label']}. {o['text']}" for o in rec["options"])
    if style in ("fig", "fig_letter"):
        # 论文 Figure 10 的原始题面：Question / Option: / (A) ...
        body = f"Question: {rec['question']}\nOption:\n" + "\n".join(
            f"({o['label']}) {o['text']}" for o in rec["options"])
        if style == "fig_letter":
            # 只加指令；"Answer:" 必须在 chat template 之后追加（见下方 suffix）
            body += "\nReply with the option's letter only, no explanation."
        content = []
        if rec["image"]:
            content.append({"type": "image"})
        content.append({"type": "text", "text": body})
        return [{"role": "user", "content": content}]
    if style == "official":
        user = (f"Question: {rec['question']} Options: {opts} "
                f"Please select the correct answer from the options above.")
        content = []
        if rec["image"]:
            content.append({"type": "image"})
        content.append({"type": "text", "text": user})
        return [{"role": "user", "content": content}]
    sys_p = "You are a multimodal decision model. Answer with a single letter."
    msgs = [{"role": "system", "content": [{"type": "text", "text": sys_p}]},
            {"role": "user", "content": []}]
    if rec["image"]:
        msgs[1]["content"].append({"type": "image"})
    msgs[1]["content"].append({"type": "text", "text": f"Question: {rec['question']}\n\nOptions:\n{opts}\n\nAnswer:"})
    return msgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--eval", default=f"{OUT}/jsonl/eval.jsonl")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--modes", nargs="+", default=["logits", "nexttok"])
    ap.add_argument("--max-img-tokens", type=int, default=512)
    ap.add_argument("--tag", default="e0")
    ap.add_argument("--per-dataset", type=int, default=0, help="每个来源最多取多少条（0=全部）")
    ap.add_argument("--prompt", default="official", choices=["official", "decision", "fig", "fig_letter"])
    ap.add_argument("--no-think", action="store_true", help="Qwen3-VL: enable_thinking=False")
    args = ap.parse_args()

    os.makedirs(RES, exist_ok=True)
    import json as _json
    from transformers import AutoProcessor, AutoConfig
    _cfg = AutoConfig.from_pretrained(args.model, local_files_only=True)
    _mt = getattr(_cfg, "model_type", "")
    if _mt.startswith("qwen3_vl"):
        from transformers import Qwen3VLForConditionalGeneration as _M
    else:
        from transformers import Qwen2_5_VLForConditionalGeneration as _M
    print(f"[setup] model_type={_mt} -> {_M.__name__}")
    proc = AutoProcessor.from_pretrained(args.model, max_pixels=args.max_img_tokens * 28 * 28, local_files_only=True)
    model = _M.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map={"": 0},
        attn_implementation="sdpa", local_files_only=True).eval()

    # 字母 token id
    # 裸字母（A=32..）与带前导空格的 ĠA（356..）都要认：
    #   - 在 "Answer:" 位置读 logits  -> 模型倾向 ĠA
    #   - 走 chat 模板生成            -> 模型倾向裸 A
    lid_forms, item = {}, {}
    for L in LETTERS:
        formes = []
        for cand in (L, f" {L}"):
            ids = proc.tokenizer.encode(cand, add_special_tokens=False)
            if len(ids) == 1 and ids[0] not in formes:
                formes.append(ids[0])
        lid_forms[L] = formes
        for t in formes:
            item[t] = L
    global MISS
    MISS = {}
    print(f"[setup] 字母: {len(lid_forms)} 个，token 形式数 {sum(len(v) for v in lid_forms.values())}")

    rows = [json.loads(l) for l in open(args.eval)]
    if args.per_dataset:
        by = defaultdict(list)
        for r in rows:
            by[r["dataset"]].append(r)
        rows = [r for v in by.values() for r in v[: args.per_dataset]]
    if args.limit:
        rows = rows[: args.limit]
    print(f"[setup] 评测 {len(rows)} 条, 来源 {dict((d, sum(1 for r in rows if r['dataset']==d)) for d in sorted({r['dataset'] for r in rows}))}")

    for mode in args.modes:
        out_path = f"{RES}/{args.tag}_{mode}.jsonl"
        results, t_all = [], []
        stat = defaultdict(lambda: {"n": 0, "ok": 0})
        tP, tD = [], []
        with open(out_path, "w") as fo:
            for i, rec in enumerate(rows):
                img = None
                if rec["image"]:
                    p = os.path.join(OUT, rec["image"])
                    try:
                        img = Image.open(p).convert("RGB")
                        # transformers 4.57 会忽略 from_pretrained 的 max_pixels，这里手动压到预算内
                        budget = args.max_img_tokens * 28 * 28
                        w, h = img.size
                        if w * h > budget:
                            sc = (budget / (w * h)) ** 0.5
                            img = img.resize((max(28, int(w * sc)), max(28, int(h * sc))), Image.BILINEAR)
                    except Exception:
                        img = None
                msgs = build_prompt(rec, args.prompt)
                try:
                    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                    enable_thinking=not args.no_think)
                except TypeError:
                    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                # 关键：Answer: 拼在 assistant 轮内部，最后一个 token 紧邻答案字母
                if args.prompt in ("fig_letter", "decision"):
                    text += "Answer:"

                t0 = time.perf_counter()
                inp = proc(text=[text], images=[img] if img else None, return_tensors="pt").to(0)
                n_in = inp["input_ids"].shape[1]
                t_pre = time.perf_counter() - t0

                valid = [o["label"] for o in rec["options"]]

                t1 = time.perf_counter()
                with torch.inference_mode():
                    if "nexttok" in mode:
                        gen = model.generate(**inp, max_new_tokens=1, do_sample=False,
                                             return_dict_in_generate=False)
                        new_tok = int(gen[0, n_in])   # 第一个新生成的 token（gen 含 prompt）
                        pred = item.get(new_tok)
                        if pred is None:
                            MISS[int(new_tok)] = MISS.get(int(new_tok), 0) + 1
                    else:
                        logits = model(**inp).logits[0, -1].float()
                        cand = [r_["label"] for r_ in rec["options"]]
                        scores = [max(logits[t].item() for t in lid_forms[L]) for L in cand]
                        pred = cand[int(torch.tensor(scores).argmax())]
                dt = (time.perf_counter() - t1) * 1000
                total = (time.perf_counter() - t0) * 1000
                t_all.append(total)
                tD.append(dt)

                ok = pred == rec["answer"]
                stat[rec["dataset"]]["n"] += 1
                stat[rec["dataset"]]["ok"] += ok
                fo.write(json.dumps({"id": rec["id"], "dataset": rec["dataset"], "pred": pred,
                                     "gold": rec["answer"], "ok": ok, "n_in": n_in,
                                     "t_pre_ms": round(t_pre * 1000, 1), "t_fwd_ms": round(dt, 1),
                                     "t_total_ms": round(total, 1)}, ensure_ascii=False) + "\n")
                if (i + 1) % 200 == 0:
                    acc = sum(v["ok"] for v in stat.values()) / sum(v["n"] for v in stat.values())
                    print(f"  [{mode}] {i+1}/{len(rows)}  acc={acc:.3f}  p50={statistics.median(t_all):.0f}ms", flush=True)

        n = sum(v["n"] for v in stat.values())
        acc = sum(v["ok"] for v in stat.values()) / n
        print(f"\n=== {mode} ===")
        print(f"总准确率 {acc:.4f}  (n={n})")
        for d, v in sorted(stat.items()):
            print(f"  {d:14} {v['ok']/v['n']:.4f}  (n={v['n']})")
        t_all_sorted = sorted(t_all)
        print(f"时延 p50={statistics.median(t_all):.0f}ms  p95={t_all_sorted[int(.95*len(t_all_sorted))-1]:.0f}ms  "
              f"p99={t_all_sorted[int(.99*len(t_all_sorted))-1]:.0f}ms")
        if MISS:
            print(f"  非字母输出 top: {sorted(MISS.items(), key=lambda x: -x[1])[:8]}")
        print(f"输出: {out_path}")


if __name__ == "__main__":
    main()
