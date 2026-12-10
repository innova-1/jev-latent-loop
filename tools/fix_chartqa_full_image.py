#!/usr/bin/env python
"""修复 chartqa_full 记录的 image 字段（用户 2026-12-01 批准）。

只改 dataset == "chartqa_full" 的行，且只改三处：image、meta.n_image_tokens、meta.n_total_tokens
（若该行原本有 n_text_tokens 则同步）。题面、选项、答案、顺序一律不动（AGENTS.md §4）。

流程（AGENTS.md §4：staging → 备份 → 原子替换，失败则整体不提交）：
  1. 逐条核对：id 序号 j 与原始 parquet 第 j 条（同一过滤规则）的题面一致；
     图片文件存在、非零、能打开；图像尺寸 == 原始 parquet 图按 max_side=1024 缩放后的尺寸。
  2. 全部通过才写 staging 文件，并对账：行数不变、非 chartqa_full 行逐字节不变、
     chartqa_full 行除上述字段外完全相同。
  3. 备份 *.bak-YYYYmmdd-HHMMSS，再 os.replace。

用法: python -I tools/fix_chartqa_full_image.py [--apply]     （默认 dry-run，只核对不写）
"""
import argparse
import glob
import io
import json
import os
import re
import shutil
import sys
import time

import pyarrow.parquet as pq
from PIL import Image

ROOT = "/ssd/yanjc/Data/awlt"
RAW = f"{ROOT}/raw/chartqa_full"
FILES = ("train.jsonl", "eval.jsonl")
ID_RE = re.compile(r"^chartqaf-(train|val|test)-(\d+)$")


def norm(x):
    return re.sub(r"\s+", " ", str(x)).strip()


def read_any(path):
    t = pq.read_table(path)
    if t.num_columns == 1 and str(t.column(0).type).startswith("struct"):
        t = t.column(0).flatten()
    return t


def expected_from_raw():
    """{(split, j): (question, (w, h))}；过滤与枚举规则与 build_mcq/build_images 完全一致。"""
    exp = {}
    for split in ("train", "val", "test"):
        j = 0
        for f in sorted(glob.glob(f"{RAW}/{split}-*.parquet")):
            t = read_any(f)
            cols = t.column_names
            for i in range(t.num_rows):
                lab = t.column("label")[i].as_py()
                lab = str(list(lab)[0]) if hasattr(lab, "__len__") and not isinstance(lab, str) else str(lab)
                if not lab.strip() or len(lab) > 40:
                    continue
                img = t.column("image")[i].as_py()
                b = img.get("bytes") if isinstance(img, dict) else None
                size = None
                if b:
                    with Image.open(io.BytesIO(b)) as im:
                        w, h = im.size
                    if max(w, h) > 1024:
                        s = 1024 / max(w, h)
                        w, h = int(w * s), int(h * s)
                    size = (w, h)
                exp[(split, j)] = (norm(t.column("query")[i].as_py()), size)
                j += 1
        print(f"[raw] {split}: {j} 条", flush=True)
    return exp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()

    exp = expected_from_raw()
    problems = []
    new_rows = {}
    n_fix = {}
    for fn in FILES:
        path = f"{ROOT}/jsonl/{fn}"
        out, n = [], 0
        with open(path, encoding="utf-8") as f:
            raw_lines = f.read().split("\n")
        if raw_lines and raw_lines[-1] == "":
            raw_lines.pop()
        for line in raw_lines:
            r = json.loads(line)
            if r.get("dataset") != "chartqa_full":
                out.append(line)
                continue
            m = ID_RE.match(r["id"])
            if not m:
                problems.append((fn, r["id"], "id 不匹配"))
                continue
            key = (m.group(1), int(m.group(2)))
            q, size = exp.get(key, (None, None))
            if q is None:
                problems.append((fn, r["id"], "原始 parquet 无此序号"))
                continue
            if norm(r["question"]) != q:
                problems.append((fn, r["id"], "题面与原始 parquet 不一致"))
                continue
            rel = f"images/chartqa_full/{m.group(1)}-{m.group(2)}.png"
            fp = f"{ROOT}/{rel}"
            if not os.path.exists(fp) or os.path.getsize(fp) == 0:
                problems.append((fn, r["id"], "图片缺失/零字节"))
                continue
            try:
                with Image.open(fp) as im:
                    sz = im.size
            except Exception as e:  # noqa: BLE001
                problems.append((fn, r["id"], f"图片打不开: {e}"))
                continue
            if size is not None and sz != size:
                problems.append((fn, r["id"], f"尺寸不一致 file={sz} raw={size}"))
                continue
            nimg = max(1, (sz[0] // 28) * (sz[1] // 28) // 4)  # 与 build_images.py 同一公式
            r["image"] = rel
            meta = r.setdefault("meta", {})
            meta["n_image_tokens"] = nimg
            meta.pop("bad_image", None)
            if "n_total_tokens" in meta:
                meta["n_total_tokens"] = meta.get("n_text_tokens", 0) + nimg
            out.append(json.dumps(r, ensure_ascii=False))
            n += 1
        new_rows[fn] = (raw_lines, out)
        n_fix[fn] = n

    print(f"[核对] 可修复: {n_fix}；问题条数: {len(problems)}", flush=True)
    for p in problems[:20]:
        print("  ", p)
    if problems:
        print("存在问题 → 整体不提交。")
        return 1

    # 对账（在写文件前）
    for fn, (old, new) in new_rows.items():
        assert len(old) == len(new), f"{fn} 行数变化 {len(old)}→{len(new)}"
        diff = 0
        for o, n_ in zip(old, new):
            if o == n_:
                continue
            ro, rn = json.loads(o), json.loads(n_)
            assert ro["dataset"] == "chartqa_full", "非 chartqa_full 行被改动"
            assert all(ro[k] == rn[k] for k in ("id", "question", "options", "answer", "dataset", "split")), "题面/选项/答案被改动"
            assert ro["image"] is None and rn["image"], "image 非预期"
            diff += 1
        assert diff == n_fix[fn], f"{fn} 改动行数 {diff} != {n_fix[fn]}"
        print(f"[对账] {fn}: 行数 {len(new)} 不变，改动 {diff} 行，仅 image/meta", flush=True)

    if not a.apply:
        print("dry-run 通过；未写任何文件。加 --apply 执行。")
        return 0

    stamp = time.strftime("%Y%m%d-%H%M%S")
    staged = {}
    for fn, (_, new) in new_rows.items():
        sp = f"{ROOT}/jsonl/{fn}.staging-{stamp}"
        with open(sp, "w", encoding="utf-8") as f:
            f.write("\n".join(new) + "\n")
        staged[fn] = sp
    for fn, sp in staged.items():  # 先全部备份，再全部替换
        shutil.copy2(f"{ROOT}/jsonl/{fn}", f"{ROOT}/jsonl/{fn}.bak-{stamp}")
    for fn, sp in staged.items():
        os.replace(sp, f"{ROOT}/jsonl/{fn}")
    print(f"[完成] 备份 *.bak-{stamp}；已原子替换 {list(staged)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
