#!/usr/bin/env python
"""视频探针·人数版：题面唯一、真值无歧义，用来检验"帧间答案翻转"是否来自题目歧义。

真值 = 该秒标注中不同 person_id 的个数（1 / 2 / ≥3）。注意这是**标注口径下的人数**
（AVA 只标注有动作的人），不等于画面里可见人数，但它在时间上是稳定且可精确复算的。

指标重点不是准确率，而是：**真值不变时模型的答案是否仍翻转**。
与 video_probe.py（"哪个动作最多"）的 52% 相比，这个数字才决定"跳帧复用"是否可行。

用法: CUDA_VISIBLE_DEVICES=3 python -I playground/video_probe_count.py OUT_JSON
"""
import argparse
import collections
import csv
import json
import os
import random
import statistics as st
import sys
import time

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from jev import data as jdata  # noqa: E402
from jev import prompts as jprompts  # noqa: E402

AVA = "/ssd/common/datasets/pose-analysis/ava"
ANN = "/ssd/yanjc/Data/awlt/raw/ava"
MODEL = "/ssd/yanjc/models/Qwen2.5-VL-3B-Instruct"
QUESTION = "How many different people are visible in this frame?"
OPTIONS = ["One person", "Two people", "Three or more people"]


def list_frames(d):
    fr = [(int(f[:-4]), os.path.join(d, f)) for f in os.listdir(d) if f.endswith(".jpg") and f[:-4].isdigit()]
    return [p for _, p in sorted(fr)]


def change_metric(pa, pb, side=64):
    def small(p):
        with Image.open(p) as im:
            return np.asarray(im.convert("L").resize((side, side), Image.BILINEAR), dtype=np.float32)
    return float(np.abs(small(pa) - small(pb)).mean() / 255.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--clips", type=int, default=12)
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--max-img-tokens", type=int, default=512)
    a = ap.parse_args()

    people = collections.defaultdict(set)
    with open(os.path.join(ANN, "ava_train_v2.2.csv"), encoding="utf-8") as f:
        for r in csv.reader(f):
            people[(r[0], int(r[1]))].add(int(r[7]))

    clips = []
    for c in sorted(os.listdir(AVA)):
        d = os.path.join(AVA, c)
        if os.path.isdir(d):
            fr = list_frames(d)
            if len(fr) >= a.frames + 40:
                clips.append((c, fr))
    step = max(1, len(clips) // a.clips)
    plan = [(c, fr[(len(fr) - a.frames) // 2: (len(fr) - a.frames) // 2 + a.frames]) for c, fr in clips[::step][: a.clips]]
    print(f"[plan] {len(plan)} clips × {a.frames}", flush=True)

    proc = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    tok = proc.tokenizer
    tok.padding_side = "left"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa", local_files_only=True).eval()
    _, forms = jdata.letter_ids(tok)
    letter_pos = {L: ids for L, ids in forms.items() if ids}
    px = jdata.max_pixels_from_tokens(a.max_img_tokens)

    def run(rec):
        t0 = time.perf_counter()
        inp, _ = jdata.collate(proc, [rec], "fig_letter", px, "real")
        t1 = time.perf_counter()
        with torch.no_grad():
            out = model(**{k: v.to(model.device) if torch.is_tensor(v) else v for k, v in inp.items()})
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        logits = out.logits[0, -1, :].float()
        sc = {L: torch.logsumexp(logits[torch.tensor(ids, device=logits.device)], 0).item()
              for L, ids in letter_pos.items()}
        return {"letter": max(sc, key=sc.get), "fwd_ms": (t2 - t1) * 1e3,
                "prep_ms": (t1 - t0) * 1e3}

    rows = []
    for ci, (video, frames) in enumerate(plan):
        for fi, fp in enumerate(frames):
            ts = int(os.path.basename(fp)[:-4])
            n = len(people.get((video, ts), ()))
            if n == 0:
                continue
            gold = jprompts.LETTERS[min(n, 3) - 1]
            rec = {"id": f"{video}-{ts}", "question": QUESTION, "image": fp,
                   "options": [{"label": jprompts.LETTERS[i], "text": t} for i, t in enumerate(OPTIONS)]}
            chg = change_metric(frames[fi - 1], fp) if fi else None
            rows.append({"clip": video, "ts": ts, "n_people": n, "gold": gold, "change": chg, "pred": run(rec)})
        print(f"[{ci+1}/{len(plan)}] {video} ({len(rows)} frames)", flush=True)

    pairs = [(x, y) for x, y in zip(rows, rows[1:]) if x["clip"] == y["clip"] and y["change"] is not None]
    sg = [(x, y) for x, y in pairs if x["gold"] == y["gold"]]
    dg = [(x, y) for x, y in pairs if x["gold"] != y["gold"]]
    same = lambda L: sum(x["pred"]["letter"] == y["pred"]["letter"] for x, y in L) / max(1, len(L))
    acc = sum(r["pred"]["letter"] == r["gold"] for r in rows) / len(rows)

    out = {
        "model": MODEL, "task": "person count (1/2/3+)", "frames": len(rows), "chance": 1 / 3,
        "acc": acc, "n_people_dist": dict(collections.Counter(r["n_people"] for r in rows)),
        "pred_dist": dict(collections.Counter(r["pred"]["letter"] for r in rows)),
        "pairs": len(pairs),
        "P_gold_same": sum(x["gold"] == y["gold"] for x, y in pairs) / max(1, len(pairs)),
        "P_ans_same": same(pairs),
        "P_ans_same_given_gold_same": same(sg),
        "P_ans_same_given_gold_diff": same(dg),
        "n_gold_same": len(sg),
        "acc_on_gold_same_pairs": sum(y["pred"]["letter"] == y["gold"] for _, y in sg) / max(1, len(sg)),
        "latency_ms": {"prep": st.median(r["pred"]["prep_ms"] for r in rows),
                       "fwd": st.median(r["pred"]["fwd_ms"] for r in rows)},
        "rows": rows,
    }
    json.dump(out, open(a.out, "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
