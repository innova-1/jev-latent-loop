#!/usr/bin/env python
"""生成污染排除表 configs/exclusions.json（只读 jsonl 与图像，不改任何数据文件）。

规则（区分大小写，只做空白归一；docs/paper-plan.md §3.1b）：
  - train_exclude: train_mmmu_test 中与 MMMU val 同题且**图像字节哈希相同**的记录 id
    （放宽选项：选项顺序/文本不同也算，只要题面与图相同）。训练时排除。
  - eval_exclude : eval.jsonl 中 scienceqa 行，题面+选项与 train.jsonl 某 scienceqa 行相同，
    且（纯文本题，或图像字节哈希相同）。评测时排除。
用法: python -I tools/build_exclusions.py OUT_JSON
"""
import collections
import hashlib
import json
import os
import re
import sys

R = "/ssd/yanjc/Data/awlt/"
ws = lambda s: re.sub(r"\s+", " ", s).strip()  # noqa: E731


def L(f):
    with open(R + "jsonl/" + f) as fh:
        return [json.loads(l) for l in fh]


def ih(r):
    im = r.get("image")
    if not im:
        return None
    im = im if isinstance(im, list) else [im]
    return tuple(hashlib.sha1(open(R + x, "rb").read()).hexdigest() for x in im)


def qo(r):
    return ws(r["question"]) + "\x00" + "\x01".join(sorted(ws(o["text"]) for o in r["options"]))


def main():
    out_path = sys.argv[1]
    val, tst = L("eval_mmmu.jsonl"), L("train_mmmu_test.jsonl")
    vk = collections.defaultdict(set)
    for v in val:
        vk[ws(v["question"])].add(ih(v))
    train_exclude = sorted(t["id"] for t in tst if ws(t["question"]) in vk and ih(t) in vk[ws(t["question"])])

    tr = [r for r in L("train.jsonl") if r["dataset"] == "scienceqa"]
    ev = [r for r in L("eval.jsonl") if r["dataset"] == "scienceqa"]
    tk = collections.defaultdict(list)
    for r in tr:
        tk[qo(r)].append(r)
    eval_exclude = []
    for r in ev:
        c = tk.get(qo(r))
        if not c:
            continue
        if not r["image"] or any(ih(t) == ih(r) for t in c):
            eval_exclude.append(r["id"])
    eval_exclude.sort()

    out = {
        "_note": "由 tools/build_exclusions.py 生成；训练读 train_exclude，评测读 eval_exclude；不改 jsonl",
        "train_exclude": {"train_mmmu_test.jsonl": train_exclude},
        "eval_exclude": {"eval.jsonl": eval_exclude},
    }
    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    os.replace(tmp, out_path)
    print("train_exclude (mmmu_test):", len(train_exclude), train_exclude[:5])
    print("eval_exclude (scienceqa):", len(eval_exclude))


if __name__ == "__main__":
    main()
