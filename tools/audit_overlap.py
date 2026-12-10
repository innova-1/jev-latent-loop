#!/usr/bin/env python
"""只读数据审计 A1–A3（docs/paper-plan.md §3.1）。不修改任何数据文件。

用法: python -I tools/audit_overlap.py JSONL_DIR OUT_JSON
匹配区分大小写（AGENTS.md §4），只做空白归一。
"""
import argparse
import collections
import hashlib
import json
import os
import re
import sys


def load(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def ws(s):
    return re.sub(r"\s+", " ", s).strip()


def h(s):
    return hashlib.sha1(s.encode()).hexdigest()[:16]


def qkey(r):
    return h(ws(r["question"]))


def qokey(r):
    opts = sorted(ws(o["text"]) for o in r["options"])
    return h(ws(r["question"]) + "\x00" + "\x01".join(opts))


def by_ds(rows):
    d = collections.defaultdict(list)
    for r in rows:
        d[r["dataset"]].append(r)
    return d


def overlap(a, b, key):
    ka = collections.Counter(key(r) for r in a)
    kb = set(key(r) for r in b)
    hit = sum(1 for r in b if key(r) in ka)
    return {"n_b": len(b), "b_rows_in_a": hit, "b_unique_keys_in_a": len(kb & set(ka))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl_dir")
    ap.add_argument("out")
    a = ap.parse_args()
    p = lambda n: os.path.join(a.jsonl_dir, n)
    train, ev = load(p("train.jsonl")), load(p("eval.jsonl"))
    mm_val, mm_test = load(p("eval_mmmu.jsonl")), load(p("train_mmmu_test.jsonl"))
    out = {}

    # ---- 基本画像：图像缺失率、选项数、答案字母分布（位置偏置）
    prof = {}
    for name, rows in [("train", train), ("eval", ev), ("mmmu_val", mm_val), ("mmmu_test_train", mm_test)]:
        for ds, rs in by_ds(rows).items():
            ans = collections.Counter(r["answer"] for r in rs)
            prof[f"{name}/{ds}"] = {
                "n": len(rs),
                "image_null": sum(1 for r in rs if not r.get("image")),
                "n_options": dict(sorted(collections.Counter(len(r["options"]) for r in rs).items())),
                "answer_dist": {k: round(v / len(rs), 3) for k, v in sorted(ans.items())},
            }
    out["profile"] = prof

    # ---- A1：训练 vs 评测 题面重叠
    tr_d, ev_d = by_ds(train), by_ds(ev)
    a1 = {}
    for ds_t, rs_t in tr_d.items():
        for ds_e, rs_e in ev_d.items():
            a1[f"train/{ds_t} -> eval/{ds_e}"] = {
                "question_only": overlap(rs_t, rs_e, qkey),
                "question+options": overlap(rs_t, rs_e, qokey),
            }
    a1["train(all) -> mmmu_val"] = {"question_only": overlap(train, mm_val, qkey),
                                    "question+options": overlap(train, mm_val, qokey)}
    a1["mmmu_test_train -> mmmu_val"] = {"question_only": overlap(mm_test, mm_val, qkey),
                                         "question+options": overlap(mm_test, mm_val, qokey)}
    a1["train(all) -> eval(all) [question_only]"] = overlap(train, ev, qkey)
    out["A1_train_vs_eval"] = a1

    # ---- 同一数据集内部重复（训练/评测各自）
    dup = {}
    for name, rows in [("train", train), ("eval", ev)]:
        for ds, rs in by_ds(rows).items():
            c = collections.Counter(qokey(r) for r in rs)
            dup[f"{name}/{ds}"] = {"n": len(rs), "dup_rows_question+options": sum(v - 1 for v in c.values() if v > 1)}
    out["within_dup"] = dup

    # ---- A2：chartqa(lmms-lab, 带图) vs chartqa_full(HuggingFaceM4, 无图)
    cq, cqf = ev_d.get("chartqa", []), ev_d.get("chartqa_full", [])
    out["A2_chartqa"] = {
        "chartqa_eval_n": len(cq), "chartqa_full_eval_n": len(cqf),
        "same_question_text": overlap(cq, cqf, qkey),
        "same_question+options": overlap(cq, cqf, qokey),
        "chartqa_image_null": sum(1 for r in cq if not r.get("image")),
        "chartqa_full_image_null_eval": sum(1 for r in cqf if not r.get("image")),
        "chartqa_full_image_null_train": sum(1 for r in tr_d.get("chartqa_full", []) if not r.get("image")),
        "chartqa_full_train_n": len(tr_d.get("chartqa_full", [])),
    }

    # ---- A3：MMLU 来源
    def mmlu_kind(r):
        return "aux" if "-aux-" in r["id"] else "subject"
    out["A3_mmlu"] = {
        "train_kinds": dict(collections.Counter(mmlu_kind(r) for r in tr_d.get("mmlu", []))),
        "eval_kinds": dict(collections.Counter(mmlu_kind(r) for r in ev_d.get("mmlu", []))),
        "train_source_repo": dict(collections.Counter(r["meta"].get("source_repo") for r in tr_d.get("mmlu", []))),
        "eval_source_repo": dict(collections.Counter(r["meta"].get("source_repo") for r in ev_d.get("mmlu", []))),
        "eval_n_subjects": len(set(r["meta"].get("subject") for r in ev_d.get("mmlu", []))),
    }

    # ---- 图像文件是否存在（相对 Data/awlt）
    root = os.path.dirname(a.jsonl_dir.rstrip("/"))
    miss = {}
    for name, rows in [("train", train), ("eval", ev), ("mmmu_val", mm_val), ("mmmu_test_train", mm_test)]:
        m = collections.Counter()
        for r in rows:
            im = r.get("image")
            if im:
                for x in (im if isinstance(im, list) else [im]):
                    if not os.path.exists(os.path.join(root, x)):
                        m[r["dataset"]] += 1
        miss[name] = dict(m)
    out["missing_image_files"] = miss

    with open(a.out, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.exit(main())
