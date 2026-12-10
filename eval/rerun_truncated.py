#!/usr/bin/env python
"""rerun_truncated.py —— 只重跑上一轮撞到生成长度上限的题，用更大的预算。

用途：先诊断哪些回答达到 max_new_tokens（token 数 >= --threshold），
再用更大的 --max-new-tokens 重跑这些题，最后原地替换回结果文件。

示例（2 卡）：
    bash eval/launch_rerun.sh 0,6 --run-dir /ssd/yanjc/results/mmmu_official/qwen3vl2b-val-greedy \
         --model Qwen3-VL-2B-Instruct --max-new-tokens 4096

单进程调试：
    python eval/rerun_truncated.py --run-dir ... --shards 2 --shard 0 --max-new-tokens 4096
    python eval/rerun_truncated.py --run-dir ... --merge
"""
import argparse
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import torch
from transformers import AutoProcessor

import importlib.util

from jev import patches, paths
from jev.models import loader

_spec = importlib.util.spec_from_file_location(
    "gen_mmmu_official", Path(__file__).resolve().parent / "gen_mmmu_official.py")
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)


def truncated_ids(run_dir: str, tokenizer, threshold: int) -> set[str]:
    """返回上一轮回答 token 数 >= threshold 的题 id。"""
    ids = set()
    for f in glob.glob(f"{run_dir}/*/parsed_output.json"):
        for r in json.load(open(f, encoding="utf-8")):
            if r["question_type"] != "multiple-choice":
                continue
            n = len(tokenizer.encode(r["response"], add_special_tokens=False))
            if n >= threshold:
                ids.add(r["id"])
    return ids


def merge(run_dir: str, shard_files: str = "output.retry*.json") -> None:
    """把重跑结果按 id 原地替换回 output.json，保持原有顺序。"""
    for subj_dir in sorted(p for p in Path(run_dir).iterdir() if p.is_dir()):
        retries = sorted(subj_dir.glob(shard_files))
        if not retries:
            continue
        fixed = {}
        for p in retries:
            for r in json.load(open(p, encoding="utf-8")):
                fixed[r["id"]] = r
        out = json.load(open(subj_dir / "output.json", encoding="utf-8"))
        replaced = 0
        for i, r in enumerate(out):
            if r["id"] in fixed:
                new = dict(fixed[r["id"]])
                new.pop("order", None)
                out[i] = new
                replaced += 1
        with open(subj_dir / "output.json", "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
        print(f"[merge] {subj_dir.name}: 替换 {replaced}/{len(fixed)} 条", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--data-dir", default=str(paths.RAW / "mmmu_official"))
    ap.add_argument("--split", default="validation")
    ap.add_argument("--model", default="Qwen3-VL-2B-Instruct")
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    ap.add_argument("--threshold", type=int, default=1020, help="判定截断的 token 阈值")
    ap.add_argument("--greedy", action="store_true", default=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()

    if args.merge:
        merge(args.run_dir)
        return 0
    if not (0 <= args.shard < args.shards):
        raise SystemExit(f"--shard 必须在 [0, {args.shards}) 内")

    model_path = paths.model_path(args.model)
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True, use_fast=False)
    if loader.model_type(model_path).startswith("qwen3_vl"):
        patches.apply_qwen3vl_patch_embed()
    model = loader.model_class(model_path).from_pretrained(
        model_path, dtype=torch.bfloat16, device_map={"": args.device}, local_files_only=True).eval()

    todo = truncated_ids(args.run_dir, processor.tokenizer, args.threshold)
    print(f"需要重跑 {len(todo)} 条（token >= {args.threshold}）", flush=True)

    idx = 0
    for subj_dir in sorted(p for p in Path(args.data_dir).iterdir() if p.is_dir()):
        pq = subj_dir / f"{args.split}-00000-of-00001.parquet"
        if not pq.exists():
            continue
        records = []
        for _, row in pd.read_parquet(pq).iterrows():
            row = row.to_dict()
            order = idx
            idx += 1
            if row["id"] not in todo or order % args.shards != args.shard:
                continue
            prompt, all_choices, index2ans = gen.build_prompt(row, "direct")
            response = gen.generate(model, processor, prompt, gen.load_images(row),
                                    args.max_new_tokens, args.greedy, args.device)
            records.append({
                "id": row["id"], "question_type": row["question_type"],
                "answer": row["answer"], "response": response,
                "all_choices": all_choices, "index2ans": index2ans, "order": order,
            })
        if records:
            out_dir = Path(args.run_dir) / subj_dir.name
            out_dir.mkdir(parents=True, exist_ok=True)
            with open(out_dir / f"output.retry{args.shard}.json", "w", encoding="utf-8") as f:
                json.dump(records, f, ensure_ascii=False, indent=1)
            print(f"[{subj_dir.name}] 重跑 {len(records)} 条", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
