#!/usr/bin/env python
"""视频模态探针：帧间冗余能否换来帧率（不训练，只推理；带 AVA 真实标签）。

数据：/ssd/common/datasets/pose-analysis/ava 的 1 fps 帧 + 刚下载的 AVA v2.2 标注
      （236 个片段全覆盖，每帧平均 4.68 条人体动作标注）。
标签构造（每帧一道四选一）：
  正确项 = 该秒出现次数最多的动作（并列取 action_id 最小）
  干扰项 = 从 80 类里随机取 3 个，**排除该秒实际出现的所有动作**（避免多标签歧义）
  选项顺序由 (video, ts) 决定的固定种子打乱 → 同一帧在各臂中选项一致
问题："Which of the following actions is performed by a person in this frame?"

每帧只跑两次前向（full=512 视觉 token，low=128），复用/自适应策略离线推演，
保证各臂时间成本口径一致。指标：准确率、与 full 的一致率、按变化率分桶的稳定性、
端到端延迟与等效帧率。

用法: CUDA_VISIBLE_DEVICES=3 python -I playground/video_probe.py OUT_JSON [--clips 12] [--frames 40]
"""
import argparse
import collections
import csv
import hashlib
import json
import os
import random
import re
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
QUESTION = "Which of the following actions is performed by a person in this frame?"


def load_action_names():
    txt = open(os.path.join(ANN, "ava_action_list_v2.2.pbtxt"), encoding="utf-8").read()
    names = {}
    for blk in re.findall(r"label \{(.*?)\}", txt, re.S):
        nm = re.search(r'name:\s*"([^"]+)"', blk)
        lid = re.search(r"label_id:\s*(\d+)", blk)
        if nm and lid:
            names[int(lid.group(1))] = nm.group(1)
    return names


def load_labels():
    key = collections.defaultdict(list)
    with open(os.path.join(ANN, "ava_train_v2.2.csv"), encoding="utf-8") as f:
        for r in csv.reader(f):
            key[(r[0], int(r[1]))].append(int(r[6]))
    return key


def list_frames(clip_dir):
    fr = [(int(f[:-4]), os.path.join(clip_dir, f)) for f in os.listdir(clip_dir)
          if f.endswith(".jpg") and f[:-4].isdigit()]
    return [p for _, p in sorted(fr)]


def change_metric(path_a, path_b, side=64):
    def small(p):
        with Image.open(p) as im:
            return np.asarray(im.convert("L").resize((side, side), Image.BILINEAR), dtype=np.float32)
    return float(np.abs(small(path_a) - small(path_b)).mean() / 255.0)


def make_rec(video, ts, path, acts, names):
    """一帧 → 一道四选一；选项顺序由 (video,ts) 固定，各臂一致。"""
    cnt = collections.Counter(acts)
    correct_id = min(cnt, key=lambda k: (-cnt[k], k))
    present = set(acts)
    pool = [n for i, n in sorted(names.items()) if i not in present]
    seed = int(hashlib.sha1(f"{video}-{ts}".encode()).hexdigest()[:8], 16)
    rng = random.Random(seed)
    distract = rng.sample(pool, 3)
    texts = [names[correct_id]] + distract
    rng.shuffle(texts)
    ai = texts.index(names[correct_id])
    return {
        "id": f"{video}-{ts}", "question": QUESTION,
        "options": [{"label": jprompts.LETTERS[i], "text": t} for i, t in enumerate(texts)],
        "image": path,
    }, jprompts.LETTERS[ai]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--clips", type=int, default=12)
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--max-img-tokens", type=int, default=512)
    ap.add_argument("--low-img-tokens", type=int, default=128)
    a = ap.parse_args()

    names = load_action_names()
    labels = load_labels()
    assert len(names) >= 70, len(names)

    clips = []
    for c in sorted(os.listdir(AVA)):
        d = os.path.join(AVA, c)
        if os.path.isdir(d):
            fr = list_frames(d)
            if len(fr) >= a.frames + 40:
                clips.append((c, fr))
    step = max(1, len(clips) // a.clips)
    chosen = clips[::step][: a.clips]
    plan = [(c, fr[(len(fr) - a.frames) // 2: (len(fr) - a.frames) // 2 + a.frames]) for c, fr in chosen]
    print(f"[plan] {len(plan)} clips × {a.frames} frames = {len(plan)*a.frames}", flush=True)

    proc = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    tok = proc.tokenizer
    tok.padding_side = "left"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa", local_files_only=True).eval()
    _, forms = jdata.letter_ids(tok)
    letter_pos = {L: ids for L, ids in forms.items() if ids}

    px_full = jdata.max_pixels_from_tokens(a.max_img_tokens)
    px_low = jdata.max_pixels_from_tokens(a.low_img_tokens)

    def run(rec, max_pixels):
        t0 = time.perf_counter()
        inp, _ = jdata.collate(proc, [rec], "fig_letter", max_pixels, "real")
        t1 = time.perf_counter()
        with torch.no_grad():
            out = model(**{k: v.to(model.device) if torch.is_tensor(v) else v for k, v in inp.items()})
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        logits = out.logits[0, -1, :].float()
        scores = {L: torch.logsumexp(logits[torch.tensor(ids, device=logits.device)], 0).item()
                  for L, ids in letter_pos.items()}
        return {"letter": max(scores, key=scores.get), "prep_ms": (t1 - t0) * 1e3,
                "fwd_ms": (t2 - t1) * 1e3,
                "vis_tokens": int(inp["image_grid_thw"].prod(-1).sum().item() // 4)}

    rows, skipped = [], 0
    for ci, (video, frames) in enumerate(plan):
        for fi, fp in enumerate(frames):
            ts = int(os.path.basename(fp)[:-4])
            acts = labels.get((video, ts))
            if not acts:
                skipped += 1
                continue
            rec, gold = make_rec(video, ts, fp, acts, names)
            chg = change_metric(frames[fi - 1], fp) if fi else None
            rows.append({"clip": video, "idx": fi, "ts": ts, "change": chg, "gold": gold,
                         "n_actions": len(set(acts)), "full": run(rec, px_full), "low": run(rec, px_low)})
        print(f"[{ci+1}/{len(plan)}] {video} done ({len(rows)} frames)", flush=True)

    ch = [r["change"] for r in rows if r["change"] is not None]
    edges = [float(np.quantile(ch, q)) for q in (0, .25, .5, .75, 1.0)]
    edges = sorted(set(edges))

    def bucket(x):
        for i in range(len(edges) - 1):
            if x <= edges[i + 1]:
                return i
        return len(edges) - 2

    stab, acc_b = collections.defaultdict(list), collections.defaultdict(list)
    for prev, cur in zip(rows, rows[1:]):
        if cur["change"] is None or prev["clip"] != cur["clip"]:
            continue
        b = bucket(cur["change"])
        stab[b].append(prev["full"]["letter"] == cur["full"]["letter"])
        acc_b[b].append(cur["full"]["letter"] == cur["gold"])
    bucket_stats = [{"lo": edges[i], "hi": edges[i + 1], "n": len(stab.get(i, [])),
                     "same_rate": (sum(stab[i]) / len(stab[i])) if stab.get(i) else None,
                     "full_acc": (sum(acc_b[i]) / len(acc_b[i])) if acc_b.get(i) else None}
                    for i in range(len(edges) - 1)]

    d_skip, d_low = float(np.quantile(ch, 0.5)), float(np.quantile(ch, 0.75))

    def eval_arm(name, pick):
        lat, acc, agree, prev = [], 0, 0, None
        for r in rows:
            kind = pick(r, prev)
            if kind == "prev":
                lat.append(0.0)
                letter = prev
            else:
                x = r["full"] if kind == "full" else r["low"]
                lat.append(x["prep_ms"] + x["fwd_ms"])
                letter = x["letter"]
            acc += int(letter == r["gold"])
            agree += int(letter == r["full"]["letter"])
            prev = letter
        return {"arm": name, "n": len(rows), "acc": acc / len(rows), "agree_with_full": agree / len(rows),
                "skip_rate": sum(1 for r in rows if pick(r, r["full"]["letter"]) == "prev") / len(rows),
                "mean_latency_ms": st.mean(lat), "fps": 1000.0 / max(1e-9, st.mean(lat))}

    def low_or_full(r, prev):
        return "low" if r["change"] is not None and r["change"] < d_low else "full"

    arms = [
        eval_arm("full_512", lambda r, p: "full"),
        eval_arm("low_128", lambda r, p: "low"),
        eval_arm("persistence(p50)", lambda r, p: "prev" if (p is not None and r["change"] is not None
                                                            and r["change"] < d_skip) else "full"),
        eval_arm("adaptive(p50/p75)", lambda r, p: "prev" if (p is not None and r["change"] is not None
                                                             and r["change"] < d_skip) else low_or_full(r, p)),
    ]

    out = {"model": MODEL, "clips": len(plan), "frames": len(rows), "skipped_no_label": skipped,
           "visual_tokens": {"full": st.median(r["full"]["vis_tokens"] for r in rows),
                             "low": st.median(r["low"]["vis_tokens"] for r in rows)},
           "change_quantiles": {str(q): float(np.quantile(ch, q)) for q in (0, .1, .25, .5, .75, .9, 1)},
           "delta_skip": d_skip, "delta_low": d_low,
           "answer_stability_by_change": bucket_stats,
           "low_vs_full_agreement": float(np.mean([r["low"]["letter"] == r["full"]["letter"] for r in rows])),
           "acc_full": float(np.mean([r["full"]["letter"] == r["gold"] for r in rows])),
           "chance": 0.25, "answer_dist_full": dict(collections.Counter(r["full"]["letter"] for r in rows)),
           "gold_dist": dict(collections.Counter(r["gold"] for r in rows)), "arms": arms, "rows": rows}
    json.dump(out, open(a.out, "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
