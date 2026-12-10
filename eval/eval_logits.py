#!/usr/bin/env python
"""eval_logits.py —— 答案位置 logits 评测（决策式读法，B2/B4/B5/B6 与 E1+ 共用）。

prefill 一次，取最后位置在各选项字母上的 logits（带空格/不带空格两种形式做 logsumexp），argmax 即答案。
不生成、不用 vLLM，全词表 logits，可挂 LoRA adapter。

示例：
  CUDA_VISIBLE_DEVICES=2 python eval/eval_logits.py --model Qwen2.5-VL-3B-Instruct --run-id b2-q25vl3b-logits
  ... --image-mode gray   (B5)     --shuffle-seed 0   (B4)     --max-img-tokens 0   (B6 原图)
  ... --adapter /ssd/yanjc/models/ckpt_xxx   (阶段 2+)
"""
import argparse, json, math, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from jev import data, paths, stats, tracking
from jev.models import loader


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="models/ 下的名字或绝对路径")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--merge", action="store_true", help="合并 LoRA 后评测")
    ap.add_argument("--eval", default=str(paths.EVAL_MMMU))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--datasets", default="", help="逗号分隔，按 rec['dataset'] 过滤（评测混合集用）")
    ap.add_argument("--prompt-style", default="fig_letter", choices=["fig", "fig_answer", "fig_letter"])
    ap.add_argument("--max-img-tokens", type=int, default=data.DEFAULT_MAX_IMG_TOKENS, help="0=原图")
    ap.add_argument("--image-mode", default="real", choices=["real", "gray", "none"])
    ap.add_argument("--shuffle-seed", type=int, default=None, help="选项随机排列的种子（B4）")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--group", default="s1-baseline")
    ap.add_argument("--wandb-mode", default=None, choices=["online", "offline", "disabled"])
    ap.add_argument("--no-register", action="store_true", help="不写 registry（调试用）")
    ap.add_argument("--out-dir", default=str(paths.RESULTS))
    args = ap.parse_args()

    rows = data.load_jsonl(args.eval)
    if args.datasets:
        keep = {d.strip() for d in args.datasets.split(",") if d.strip()}
        n0 = len(rows)
        rows = [r for r in rows if r.get("dataset") in keep]
        print(f"[datasets] {sorted(keep)}: {n0} -> {len(rows)} 条", flush=True)
    if args.limit:
        rows = rows[: args.limit]
    if args.shuffle_seed is not None:
        rows = [data.shuffle_options(r, args.shuffle_seed) for r in rows]
    max_pixels = data.max_pixels_from_tokens(args.max_img_tokens)

    cfg = vars(args) | {"n": len(rows), "eval_sha1": tracking.file_sha1(args.eval), "reading": "logits"}
    tr = tracking.init_tracker(args.run_id, args.group, cfg, tags=["eval", "logits", Path(args.model).name],
                               job_type="eval", mode=args.wandb_mode)

    path = paths.model_path(args.model)
    proc = loader.load_processor(path)
    model = loader.load_model(path, args.adapter, "cuda:0", attn=args.attn, merge=args.merge)
    dev = next(model.parameters()).device
    target, forms = data.letter_ids(proc.tokenizer)

    out_rows, t_fwd, t0 = [], 0.0, time.time()
    for b in range(0, len(rows), args.batch_size):
        recs = rows[b: b + args.batch_size]
        inp, _ = data.collate(proc, recs, args.prompt_style, max_pixels, args.image_mode)
        inp = {k: v.to(dev) if torch.is_tensor(v) else v for k, v in inp.items()}
        torch.cuda.synchronize(); t1 = time.perf_counter()
        with torch.inference_mode():
            try:
                logits = model(**inp, logits_to_keep=1).logits[:, -1, :]
            except TypeError:
                logits = model(**inp).logits[:, -1, :]
        torch.cuda.synchronize(); t_fwd += time.perf_counter() - t1
        logp = torch.log_softmax(logits.float(), dim=-1).cpu()
        for rec, lp in zip(recs, logp):
            valid = [o["label"] for o in rec["options"]]
            sc = {L: torch.logsumexp(lp[forms[L]], 0).item() for L in valid if forms.get(L)}
            z = torch.tensor(list(sc.values()))
            prob = torch.softmax(z, 0).tolist()
            pred = max(sc, key=sc.get)
            top2 = sorted(prob, reverse=True)[:2]
            out_rows.append({
                "id": rec["id"], "subject": (rec.get("meta") or {}).get("subject"),
                "pred": pred, "gold": rec["answer"], "ok": pred == rec["answer"],
                "probs": dict(zip(sc.keys(), [round(p, 4) for p in prob])),
                "margin": round(top2[0] - (top2[1] if len(top2) > 1 else 0), 4),
                "letter_mass": round(math.exp(torch.logsumexp(z, 0).item()), 4)})
        if (b // args.batch_size) % 10 == 0:
            done = len(out_rows)
            print(f"[{done}/{len(rows)}] acc={sum(r['ok'] for r in out_rows)/done:.4f} {time.time()-t0:.0f}s", flush=True)

    ok = [r["ok"] for r in out_rows]
    acc, lo, hi = stats.acc_ci(ok)
    by_subj = stats.by_group(out_rows, "subject")
    ms_per = t_fwd / len(out_rows) * 1000
    print(f"\n=== {args.run_id} ===\nacc={acc:.4f}  95%CI=[{lo:.4f},{hi:.4f}]  n={len(ok)}  "
          f"前向 {ms_per:.0f} ms/条（batch={args.batch_size}）  字母概率质量均值 "
          f"{sum(r['letter_mass'] for r in out_rows)/len(out_rows):.3f}", flush=True)

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.run_id}.jsonl"
    tmp = out_path.with_suffix(".jsonl.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(out_path)
    meta = {"run_id": args.run_id, "reading": "logits", "acc": acc, "ci": [lo, hi], "n": len(ok),
            "ms_per_sample_fwd": ms_per, "args": vars(args), "eval_sha1": cfg["eval_sha1"]}
    (out_dir / f"{args.run_id}.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))

    tr.log({"eval/acc": acc, "eval/ci_lo": lo, "eval/ci_hi": hi, "eval/ms_per_sample": ms_per})
    tr.summary({"acc": acc, "ci_lo": lo, "ci_hi": hi, "n": len(ok)})
    tr.table("eval/by_subject", ["subject", "n", "acc"], [[k, n, a] for k, (n, a) in by_subj.items()])
    tr.file(out_path, args.run_id)
    if not args.no_register:
        tracking.append_registry({"run_id": args.run_id, "stage": args.group, "reading": "logits",
                                  "model": args.model, "adapter": args.adapter, "prompt_style": args.prompt_style,
                                  "max_img_tokens": args.max_img_tokens, "image_mode": args.image_mode,
                                  "shuffle_seed": args.shuffle_seed, "n": len(ok), "acc": acc, "ci": [lo, hi],
                                  "result": str(out_path), "wandb": tr.url, "eval_sha1": cfg["eval_sha1"]})
    tr.finish()


if __name__ == "__main__":
    main()
