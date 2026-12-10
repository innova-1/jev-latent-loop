#!/usr/bin/env python
"""eval_generate.py —— 生成式评测（对齐官方协议）

与 eval_baseline.py 的区别：
  * 图像不设 max_pixels 上限，用模型自带 preprocessor 默认值
  * 用模型自带 generation_config（do_sample/temperature/top_p/top_k）
  * 让模型生成完整回复，再用正则抽最终答案（官方做法）
  * 记录生成 token 数，便于看"想多久"

用法：
  python eval_generate.py --model .../Qwen3-VL-2B-Instruct --limit 100 --tag probe
  python eval_generate.py --model ... --greedy --tag full
"""
import argparse, json, os, re, statistics, sys, time
from collections import defaultdict

import torch
from PIL import Image

ROOT = os.environ.get("AWT_ROOT", "/ssd/yanjc")
OUT = f"{ROOT}/Data/awlt"
RES = f"{ROOT}/results/awlt"
LETTERS = [chr(ord("A") + i) for i in range(24)]

# 官方 MMMU 题面格式（论文 Figure 10）：
#   Question: ...
#   Option:
#   (A) ...
#   (B) ...
def fig_prompt(rec):
    opts = "\n".join(f"({o['label']}) {o['text']}" for o in rec["options"])
    return (f"Question: {rec['question']}\nOption:\n{opts}"
            "\nAnswer with the option's letter only, e.g. A.\nAnswer:")

class PresencePenalty:
    """官方 VL 超参里的 presence_penalty=1.5。
    transformers 4.57 的 generate 不认这个参数，这里手写一个等价的 LogitsProcessor：
    已经出现过的 token，其 logit 减去 penalty。"""
    def __init__(self, penalty):
        self.penalty = float(penalty)

    def __call__(self, input_ids, scores):
        for i in range(input_ids.size(0)):
            uniq = torch.unique(input_ids[i])
            scores[i, uniq] -= self.penalty
        return scores


PATTERNS = [
    re.compile(r"answer\s*(?:is|:)\s*\(?([A-J])\)?", re.I),
    re.compile(r"correct\s+(?:answer|option)\s*(?:is|:)?\s*\(?([A-J])\)?", re.I),
    re.compile(r"答案\s*(?:是|为|:)?\s*\(?([A-J])\)?"),
    re.compile(r"^\s*\(?([A-J])\)?\s*$"),
]


def parse_answer(text, valid):
    for p in PATTERNS:
        for m in reversed(p.findall(text)):
            if m in valid:
                return m
    # 兜底：从后往前找独立的候选字母
    for ch in reversed(text):
        if ch in valid:
            return ch
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--eval", default=f"{OUT}/jsonl/eval_mmmu.jsonl")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=16384, help="官方 out_seq_length")
    ap.add_argument("--greedy", action="store_true", help="覆盖模型 config，用贪心")
    ap.add_argument("--tag", default="gen")
    ap.add_argument("--presence-penalty", type=float, default=1.5, help="官方 VL = 1.5；0 表示关闭")
    args = ap.parse_args()

    os.makedirs(RES, exist_ok=True)
    from transformers import AutoProcessor, AutoConfig
    cfg = AutoConfig.from_pretrained(args.model, local_files_only=True)
    mt = getattr(cfg, "model_type", "")
    if mt.startswith("qwen3_vl"):
        from transformers import Qwen3VLForConditionalGeneration as M
    else:
        from transformers import Qwen2_5_VLForConditionalGeneration as M
    print(f"[setup] {mt} -> {M.__name__}", flush=True)

    # 不传 max_pixels：用模型自带 preprocessor 默认（shortest 65536 / longest 极大）
    proc = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = M.from_pretrained(args.model, dtype=torch.bfloat16, device_map={"": 0},
                              local_files_only=True).eval()
    gc = model.generation_config
    print(f"[setup] generation_config: do_sample={gc.do_sample} T={gc.temperature} "
          f"top_p={gc.top_p} top_k={gc.top_k}", flush=True)

    rows = [json.loads(l) for l in open(args.eval)]
    if args.limit:
        rows = rows[: args.limit]

    out_path = f"{RES}/{args.tag}.jsonl"
    stat = defaultdict(lambda: {"n": 0, "ok": 0})
    t_all, ngen, miss = [], [], 0
    with open(out_path, "w") as fo:
        for i, rec in enumerate(rows):
            user = fig_prompt(rec)
            msgs = [{"role": "user", "content": [{"type": "image"},
                                                 {"type": "text", "text": user}]}]
            text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            img = Image.open(os.path.join(OUT, rec["image"])).convert("RGB")
            inp = proc(text=[text], images=[img], return_tensors="pt").to(0)
            n_in = inp["input_ids"].shape[1]

            t0 = time.perf_counter()
            # 官方 VL 生成超参（README「Generation Hyperparameters - VL」）
            kw = dict(max_new_tokens=args.max_new_tokens)   # 默认 16384
            if args.greedy:
                kw.update(do_sample=False)
            else:
                # presence_penalty 在 transformers 4.57 的 generate 里不被支持（会抛 ValueError），
                # 先用官方其余四项：T/top_p/top_k/repetition_penalty
                kw.update(do_sample=True, temperature=0.7, top_p=0.8, top_k=20,
                          repetition_penalty=1.0)
                if args.presence_penalty > 0:
                    from transformers import LogitsProcessorList
                    kw["logits_processor"] = LogitsProcessorList(
                        [PresencePenalty(args.presence_penalty)])
            with torch.inference_mode():
                gen = model.generate(**inp, **kw)
            dt = (time.perf_counter() - t0) * 1000
            new = gen[0, n_in:]
            reply = proc.tokenizer.decode(new, skip_special_tokens=True)
            n_new = int(new.shape[0])

            valid = [o["label"] for o in rec["options"]]
            pred = parse_answer(reply, valid)
            if pred is None:
                miss += 1
            ok = pred == rec["answer"]
            stat[rec["dataset"]]["n"] += 1
            stat[rec["dataset"]]["ok"] += ok
            t_all.append(dt); ngen.append(n_new)
            fo.write(json.dumps({"id": rec["id"], "dataset": rec["dataset"], "pred": pred,
                                 "gold": rec["answer"], "ok": ok, "n_in": n_in,
                                 "n_gen": n_new, "t_ms": round(dt, 1),
                                 "reply": reply[-200:]}, ensure_ascii=False) + "\n")
            fo.flush()
            if (i + 1) % 20 == 0:
                acc = sum(v["ok"] for v in stat.values()) / sum(v["n"] for v in stat.values())
                print(f"  {i+1}/{len(rows)} acc={acc:.3f} 平均生成 {statistics.mean(ngen):.0f} tok  "
                      f"p50={statistics.median(t_all):.0f}ms", flush=True)

    n = sum(v["n"] for v in stat.values())
    acc = sum(v["ok"] for v in stat.values()) / n
    print(f"\n=== {args.tag} ===")
    print(f"准确率 {acc:.4f}  (n={n}, 解析失败 {miss})")
    print(f"平均生成 {statistics.mean(ngen):.0f} tok  时延 p50={statistics.median(t_all):.0f}ms "
          f"p95={sorted(t_all)[int(.95*len(t_all))-1]:.0f}ms")
    print(f"输出 {out_path}")


if __name__ == "__main__":
    main()
