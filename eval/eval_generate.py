#!/usr/bin/env python
"""eval_generate.py —— vLLM 生成式评测（B1 官方长生成 / B3 强制短答），支持 LoRA。

官方超参（Qwen-VL）：采样 T=0.7 top_p=0.8 top_k=20 presence_penalty=1.5；--greedy 为贪心。
B1：--prompt-style fig --max-tokens 2048        （模型自由推理，易被截断）
B3：--prompt-style fig_letter --max-tokens 8    （强制短答，剥离截断因素）

示例：
  CUDA_VISIBLE_DEVICES=4 python eval/eval_generate.py --model Qwen2.5-VL-3B-Instruct \
      --prompt-style fig_letter --max-tokens 8 --greedy --run-id b3-q25vl3b-short
"""
import argparse, json, re, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jev import data, paths, prompts, stats, tracking
from jev.official_parse import parse_multi_choice_official

PATTERNS = [
    re.compile(r"(?:answer|option)\s*(?:is|:)\s*\(?\b([A-J])\b\)?", re.I),
    re.compile(r"correct\s+(?:answer|option)\s*(?:is|:)?\s*\(?\b([A-J])\b\)?", re.I),
    re.compile(r"答案\s*(?:是|为|:)?\s*\(?\b([A-J])\b\)?"),
    re.compile(r"^\s*\(?([A-J])\)?\s*$"),
]


def parse_answer(text: str, valid):
    """与旧 eval_vllm.parse_answer 同逻辑：显式 answer is X → 最后一个独立大写字母 → (X)。"""
    for p in PATTERNS:
        hits = [m.group(1) for m in p.finditer(text) if m.group(1) in valid]
        if hits:
            return hits[-1]
    st = [m.group(0) for m in re.finditer(r"(?<![A-Za-z])[A-J](?![A-Za-z])", text) if m.group(0) in valid]
    if st:
        return st[-1]
    for m in reversed(list(re.finditer(r"\(([A-J])\)", text))):
        if m.group(1) in valid:
            return m.group(1)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lora", default=None, help="LoRA adapter 目录（vLLM enable_lora）")
    ap.add_argument("--eval", default=str(paths.EVAL_MMMU))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--prompt-style", default="fig", choices=list(prompts.STYLES))
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--parser", default="own", choices=["own", "official"], help="official=MMMU 官方解析（找不到候选时随机猜）")
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-img-tokens", type=int, default=data.DEFAULT_MAX_IMG_TOKENS, help="0=原图")
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-util", type=float, default=0.85)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--group", default="s1-baseline")
    ap.add_argument("--wandb-mode", default=None, choices=["online", "offline", "disabled"])
    ap.add_argument("--no-register", action="store_true")
    ap.add_argument("--out-dir", default=str(paths.RESULTS))
    args = ap.parse_args()

    rows = data.load_jsonl(args.eval, args.limit)
    max_pixels = data.max_pixels_from_tokens(args.max_img_tokens)
    cfg = vars(args) | {"n": len(rows), "eval_sha1": tracking.file_sha1(args.eval), "reading": "generate"}
    tr = tracking.init_tracker(args.run_id, args.group, cfg, tags=["eval", "generate", Path(args.model).name],
                               job_type="eval", mode=args.wandb_mode)

    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    path = paths.model_path(args.model)
    proc = AutoProcessor.from_pretrained(path, local_files_only=True)
    inputs = []
    for rec in rows:
        img = data.load_image(rec, max_pixels)            # 传 PIL 对象，避免 vLLM 重复计数图片
        prompt = prompts.build_prompt(proc, rec, args.prompt_style, with_image=img is not None)
        item = {"prompt": prompt}
        if img is not None:
            item["multi_modal_data"] = {"image": img}
        inputs.append(item)

    t0 = time.time()
    llm = LLM(model=path, max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_util,
              limit_mm_per_prompt={"image": 1}, seed=args.seed, enable_lora=bool(args.lora))
    print(f"[setup] vLLM 加载 {time.time()-t0:.0f}s，样本 {len(inputs)}", flush=True)
    if args.greedy:
        sp = SamplingParams(temperature=0.0, presence_penalty=1.5, max_tokens=args.max_tokens)
    else:
        sp = SamplingParams(temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5,
                            max_tokens=args.max_tokens, seed=args.seed)
    lora_req = LoRARequest("adapter", 1, args.lora) if args.lora else None

    t1 = time.time()
    outs = llm.generate(inputs, sp, lora_request=lora_req)
    dt = time.time() - t1

    out_rows = []
    for rec, o in zip(rows, outs):
        c = o.outputs[0]
        valid = [x["label"] for x in rec["options"]]
        fallback = False
        if args.parser == "official":
            i2a = {x["label"]: x["text"] for x in rec["options"]}
            pred, fallback = parse_multi_choice_official(c.text, valid, i2a, rec["id"])
        else:
            pred = parse_answer(c.text, valid)
        out_rows.append({"id": rec["id"], "subject": (rec.get("meta") or {}).get("subject"),
                         "pred": pred, "gold": rec["answer"], "ok": pred == rec["answer"],
                         "n_gen": len(c.token_ids), "truncated": c.finish_reason == "length",
                         "random_fallback": fallback, "reply": c.text[-4000:]})
    ok = [r["ok"] for r in out_rows]
    acc, lo, hi = stats.acc_ci(ok)
    n_trunc = sum(r["truncated"] for r in out_rows)
    n_miss = sum(r["pred"] is None for r in out_rows)
    n_fb = sum(r["random_fallback"] for r in out_rows)
    sub = {k: v for k, v in {
        "未截断": [r["ok"] for r in out_rows if not r["truncated"]],
        "截断": [r["ok"] for r in out_rows if r["truncated"]]}.items() if v}
    print(f"\n=== {args.run_id} ===\nacc={acc:.4f}  95%CI=[{lo:.4f},{hi:.4f}]  n={len(ok)}  "
          f"解析失败 {n_miss}  随机兜底 {n_fb}  截断 {n_trunc}  平均生成 {sum(r['n_gen'] for r in out_rows)/len(out_rows):.0f} tok  "
          f"生成 {dt:.0f}s", flush=True)
    for k, v in sub.items():
        print(f"  {k}: n={len(v)} acc={sum(v)/len(v):.4f}")

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.run_id}.jsonl"
    tmp = out_path.with_suffix(".jsonl.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(out_path)
    (out_dir / f"{args.run_id}.meta.json").write_text(json.dumps(
        {"run_id": args.run_id, "reading": "generate", "acc": acc, "ci": [lo, hi], "n": len(ok),
         "n_truncated": n_trunc, "n_parse_fail": n_miss, "n_random_fallback": n_fb, "args": vars(args), "eval_sha1": cfg["eval_sha1"]},
        ensure_ascii=False, indent=1))

    by_subj = stats.by_group(out_rows, "subject")
    tr.log({"eval/acc": acc, "eval/ci_lo": lo, "eval/ci_hi": hi, "eval/trunc_rate": n_trunc / len(ok)})
    tr.summary({"acc": acc, "ci_lo": lo, "ci_hi": hi, "n": len(ok), "n_truncated": n_trunc, "n_parse_fail": n_miss})
    tr.table("eval/by_subject", ["subject", "n", "acc"], [[k, n, a] for k, (n, a) in by_subj.items()])
    tr.file(out_path, args.run_id)
    if not args.no_register:
        tracking.append_registry({"run_id": args.run_id, "stage": args.group, "reading": "generate",
                                  "model": args.model, "adapter": args.lora, "prompt_style": args.prompt_style,
                                  "max_tokens": args.max_tokens, "greedy": args.greedy, "seed": args.seed,
                                  "max_img_tokens": args.max_img_tokens, "n": len(ok), "acc": acc, "ci": [lo, hi],
                                  "n_truncated": n_trunc, "n_parse_fail": n_miss, "n_random_fallback": n_fb, "parser": args.parser, "result": str(out_path),
                                  "wandb": tr.url, "eval_sha1": cfg["eval_sha1"]})
    tr.finish()


if __name__ == "__main__":
    main()
