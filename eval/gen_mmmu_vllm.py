#!/usr/bin/env python
"""gen_mmmu_vllm.py —— 用 vLLM 批量生成 MMMU 答案（比 HF 单条快 15–20 倍）。

产物与 gen_mmmu_official.py 完全一致：<out>/<Category>/output.json，
可直接交给 MMMU 官方 main_parse_and_eval.py 打分。

题面为官方 direct 模板：
    "{question}\n(A) ...\n\nAnswer with the option's letter from the given choices directly."

示例：
    CUDA_VISIBLE_DEVICES=3 python eval/gen_mmmu_vllm.py \
        --model Qwen3-VL-2B-Instruct --max-tokens 16384 \
        --out /ssd/yanjc/results/mmmu_official/qwen3vl2b-val-vllm16384
"""
import argparse
import ast
import io
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from PIL import Image
from transformers import AutoProcessor
from vllm import LLM, SamplingParams

from jev import paths

MCQ_INSTRUCTION = "Answer with the option's letter from the given choices directly."
OPEN_INSTRUCTION = "Answer the question using a single word or phrase."


def build(row: dict):
    raw = row["options"]
    options = ast.literal_eval(raw) if isinstance(raw, str) else list(raw)
    if row["question_type"] == "multiple-choice":
        letters = [chr(ord("A") + i) for i in range(len(options))]
        block = "".join(f"({L}) {opt}\n" for L, opt in zip(letters, options))
        prompt = f"{row['question']}\n{block}\n{MCQ_INSTRUCTION}"
        return prompt, letters, dict(zip(letters, options))
    return f"{row['question']}\n\n{OPEN_INSTRUCTION}", [], {}


def images_of(row: dict):
    out = []
    for i in range(1, 8):
        blob = row.get(f"image_{i}")
        if blob is not None:
            out.append(Image.open(io.BytesIO(blob["bytes"])).convert("RGB"))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen3-VL-2B-Instruct")
    ap.add_argument("--data-dir", default=str(paths.RAW / "mmmu_official"))
    ap.add_argument("--split", default="validation")
    ap.add_argument("--subjects", nargs="*", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=16384)
    # 官方 VL 推荐超参（greedy=false）
    ap.add_argument("--greedy", action="store_true", help="改为贪心（temperature=0）")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    ap.add_argument("--presence-penalty", type=float, default=1.5)
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--gpu-util", type=float, default=0.85)
    ap.add_argument("--tp", type=int, default=1, help="张量并行卡数")
    ap.add_argument("--limit-per-subject", type=int, default=0)
    args = ap.parse_args()

    model_path = paths.model_path(args.model)
    proc = AutoProcessor.from_pretrained(model_path, local_files_only=True, use_fast=False)

    t0 = time.time()
    llm = LLM(model=model_path, max_model_len=args.max_model_len, dtype="bfloat16",
              gpu_memory_utilization=args.gpu_util, limit_mm_per_prompt={"image": 7},
              tensor_parallel_size=args.tp)
    print(f"[setup] vLLM 加载 {time.time()-t0:.0f}s", flush=True)

    sp = SamplingParams(
        temperature=0.0 if args.greedy else args.temperature,
        max_tokens=args.max_tokens,
        top_p=args.top_p,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
        presence_penalty=args.presence_penalty,
    )
    print(f"[sampling] greedy={args.greedy} T={args.temperature} top_p={args.top_p} "
          f"top_k={args.top_k} rep={args.repetition_penalty} pres={args.presence_penalty} "
          f"max_tokens={args.max_tokens}", flush=True)
    data_dir = Path(args.data_dir)
    subjects = args.subjects or sorted(p.name for p in data_dir.iterdir() if p.is_dir())
    out_root = Path(args.out)

    for subject in subjects:
        pq = data_dir / subject / f"{args.split}-00000-of-00001.parquet"
        if not pq.exists():
            print(f"[skip] {subject}", flush=True)
            continue
        df = pd.read_parquet(pq)
        if args.limit_per_subject:
            df = df.head(args.limit_per_subject)

        items, metas = [], []
        for _, r in df.iterrows():
            row = r.to_dict()
            prompt, letters, index2ans = build(row)
            imgs = images_of(row)
            msgs = [{"role": "user", "content": [{"type": "image", "image": im} for im in imgs]
                     + [{"type": "text", "text": prompt}]}]
            text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            item = {"prompt": text}
            if imgs:
                item["multi_modal_data"] = {"image": imgs}
            items.append(item)
            metas.append({"id": row["id"], "question_type": row["question_type"],
                          "answer": row["answer"], "all_choices": letters,
                          "index2ans": index2ans})

        t1 = time.time()
        outs = llm.generate(items, sp)
        records, n_len = [], 0
        for m, o in zip(metas, outs):
            c = o.outputs[0]
            n_len += int(c.finish_reason == "length")
            records.append({**m, "response": c.text,
                            "n_gen": len(c.token_ids), "finish": c.finish_reason})
        out_dir = out_root / subject
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "output.json", "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=1)
        print(f"[{subject}] {len(records)} 条，{time.time()-t1:.0f}s，撞上限 {n_len}", flush=True)

    print(f"全部完成 {time.time()-t0:.0f}s -> {out_root}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
