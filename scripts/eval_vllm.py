#!/usr/bin/env python
"""eval_vllm.py —— 用 vLLM 批量评测 MMMU validation（对齐官方生成协议）

配置（官方 VL 超参）：
  temperature=0.7  top_p=0.8  top_k=20  repetition_penalty=1.0  presence_penalty=1.5
  max_tokens 由参数决定（默认 2048）
prompt：Question: ... / Option: / (A) ...（论文 Figure 10 格式）

用法：
  python eval_vllm.py --tag q3vl2b_vllm --limit 100      # 冒烟
  python eval_vllm.py --tag q3vl2b_vllm_full             # 全量 816
"""
import argparse, json, os, re, statistics, time
from collections import defaultdict

ROOT = os.environ.get("AWT_ROOT", "/ssd/yanjc")
OUT = f"{ROOT}/Data/awlt"
RES = f"{ROOT}/results/awlt"

# 只认「独立的」大写字母：不能是单词的一部分（如 "A" 在 "A is" 里算，
# 但 "A" 在 "Average" 里不算）。用边界断言代替简单 findall。
PATTERNS = [
    re.compile(r"(?:answer|option)\s*(?:is|:)\s*\(?\b([A-J])\b\)?", re.I),
    re.compile(r"correct\s+(?:answer|option)\s*(?:is|:)?\s*\(?\b([A-J])\b\)?", re.I),
    re.compile(r"答案\s*(?:是|为|:)?\s*\(?\b([A-J])\b\)?"),
    re.compile(r"^\s*\(?([A-J])\)?\s*$"),
]


def _standalone(text, valid):
    """返回文本里所有'独立出现'的候选大写字母（前后都不是字母），按出现顺序。"""
    out = []
    for m in re.finditer(r"(?<![A-Za-z])[A-J](?![A-Za-z])", text):
        ch = m.group(0)
        if ch in valid:
            out.append((m.start(), ch))
    return out


def parse_answer(text, valid):
    # 1) 显式 "answer is X" 之类
    for p in PATTERNS:
        hits = [m.group(1) for m in p.finditer(text) if m.group(1) in valid]
        if hits:
            return hits[-1]
    # 2) 独立大写字母，取最后出现的
    st = _standalone(text, valid)
    if st:
        return st[-1][1]
    # 3) 兜底：括号里的字母 (X)
    for m in reversed(list(re.finditer(r"\(([A-J])\)", text))):
        if m.group(1) in valid:
            return m.group(1)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=f"{ROOT}/models/Qwen3-VL-2B-Instruct")
    ap.add_argument("--eval", default=f"{OUT}/jsonl/eval_mmmu.jsonl")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-util", type=float, default=0.85)
    ap.add_argument("--tag", default="vllm")
    ap.add_argument("--n-shot", type=int, default=0, help="从 MMMU dev 取 N 个示例做 few-shot（纯文本）")
    ap.add_argument("--greedy", action="store_true", help="贪心解码（do_sample=False）")
    ap.add_argument("--mode", default="generate", choices=["generate", "logits"],
                    help="logits=只生成 1 个 token 并读其 logprobs，等价 prefill logits")
    ap.add_argument("--prompt-style", default="fig", choices=["fig", "fig_answer", "fig_letter"],
                    help="fig=论文原题面; fig_answer=末尾加 Answer:; fig_letter=再加'只输出字母'")
    args = ap.parse_args()

    os.makedirs(RES, exist_ok=True)
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    proc = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    rows = [json.loads(l) for l in open(args.eval)]
    if args.limit:
        rows = rows[: args.limit]

    from PIL import Image
    import glob as _glob, sys as _sys
    _sys.path.insert(0, "/home/yanjc/jev-latent-loop/scripts")
    import build_mcq as B

    # few-shot 示例池（官方 dev 分片，纯文本，不带图）
    shots = []
    if args.n_shot > 0:
        pool = []
        for f in sorted(_glob.glob(f"{B.RAW}/mmmu_official/*/dev-00000-of-*.parquet")):
            df = B.rp(f)
            for _, r in df.iterrows():
                if str(r.get("question_type", "")).lower() != "multiple-choice":
                    continue
                try:
                    texts = eval(r["options"]) if isinstance(r["options"], str) else list(r["options"])
                    ans = str(r["answer"]).strip()
                    o = B.to_options(texts, B.LETTERS.index(ans))
                except Exception:
                    continue
                if o:
                    pool.append((B.norm(r["question"]), o[0], o[1]))
        import random as _rnd
        _rnd.Random(0).shuffle(pool)
        shots = pool[: args.n_shot]
        print(f"[setup] few-shot 示例 {len(shots)} 个（纯文本）", flush=True)

    prompts, mms = [], []
    for rec in rows:
        opts = "\n".join(f"({o['label']}) {o['text']}" for o in rec["options"])
        # 传 PIL 对象而非路径：传路径时 vLLM 解析 chat template 会重复计数图片
        img = Image.open(os.path.join(OUT, rec["image"])).convert("RGB")
        body = ""
        for (sq, sopts, sans) in shots:
            body += f"Question: {sq}\nOption:\n" + "\n".join(
                f"({o['label']}) {o['text']}" for o in sopts) + f"\nAnswer: {sans}\n\n"
        body += f"Question: {rec['question']}\nOption:\n{opts}"
        if args.prompt_style == "fig_letter":
            body += "\nReply with the option's letter only, no explanation."
        msgs = [{"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": body}]}]
        prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        # 关键：Answer: 必须在 assistant 轮内部（模板之后），否则模型会先长篇推理
        if args.prompt_style == "fig_answer":
            prompt += "Answer:"
        elif args.prompt_style == "fig_letter":
            prompt += "Answer:"
        prompts.append(prompt)
        mms.append({"image": img})

    t0 = time.time()
    llm = LLM(model=args.model, max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_util,
              limit_mm_per_prompt={"image": 1})
    print(f"[setup] vLLM 加载 {time.time()-t0:.0f}s，样本 {len(prompts)}", flush=True)

    if args.mode == "logits":
        sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
    elif args.greedy:
        sp = SamplingParams(temperature=0.0, repetition_penalty=1.0,
                            presence_penalty=1.5, max_tokens=args.max_tokens)
    else:
        sp = SamplingParams(temperature=0.7, top_p=0.8, top_k=20,
                            repetition_penalty=1.0, presence_penalty=1.5,
                            max_tokens=args.max_tokens)
    inputs = [{"prompt": p, "multi_modal_data": m} for p, m in zip(prompts, mms)]

    t1 = time.time()
    outs = llm.generate(inputs, sp)
    dt = time.time() - t1
    print(f"[gen] {len(outs)} 条用时 {dt:.0f}s（{dt/len(outs):.2f}s/条）", flush=True)

    stat = defaultdict(lambda: {"n": 0, "ok": 0})
    ngen, miss = [], 0
    out_path = f"{RES}/{args.tag}.jsonl"
    with open(out_path, "w") as fo:
        for rec, o in zip(rows, outs):
            out0 = o.outputs[0]
            text = out0.text
            n = len(out0.token_ids)
            valid = [x["label"] for x in rec["options"]]
            if args.mode == "logits":
                lp = out0.logprobs[0] if out0.logprobs else {}
                scores = {}
                for L in valid:
                    best = -1e9
                    for cand in (" " + L, L):
                        ids = proc.tokenizer.encode(cand, add_special_tokens=False)
                        if len(ids) == 1 and ids[0] in lp:
                            best = max(best, lp[ids[0]].logprob)
                    scores[L] = best
                pred = max(scores, key=scores.get) if scores and max(scores.values()) > -1e8 else None
            else:
                pred = parse_answer(text, valid)
            if pred is None:
                miss += 1
            ok = pred == rec["answer"]
            stat[rec["dataset"]]["n"] += 1
            stat[rec["dataset"]]["ok"] += ok
            ngen.append(n)
            fo.write(json.dumps({"id": rec["id"], "dataset": rec["dataset"], "pred": pred,
                                 "gold": rec["answer"], "ok": ok, "n_gen": n,
                                 "reply_full": text[-4000:]}, ensure_ascii=False) + "\n")

    tot = sum(v["n"] for v in stat.values())
    acc = sum(v["ok"] for v in stat.values()) / tot
    print(f"\n=== {args.tag} ===")
    print(f"准确率 {acc:.4f}  (n={tot}, 解析失败 {miss})")
    print(f"平均生成 {statistics.mean(ngen):.0f} tok，打满上限 {sum(1 for x in ngen if x>=args.max_tokens)} 条")
    print(f"总耗时 {dt+time.time()-t0:.0f}s  输出 {out_path}")


if __name__ == "__main__":
    main()
