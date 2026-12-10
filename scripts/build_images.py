#!/usr/bin/env python
"""build_images.py —— 给已有 JSONL 的第二阶段：解出图片 + 补真实 token 统计。

背景：ChartQA 相关的记录（chartqa / chartqa_full）、以及对已有集的补统计，不需要重跑
      慢速的 ScienceQA 解图，只要针对缺图/缺统计的记录补一遍。

用法：
  python build_images.py --datasets chartqa_full mmlu            # 只处理这些来源
  python build_images.py --datasets chartqa_full --tokenize      # 同时用 tokenizer 补真实 token 数
"""
import argparse, hashlib, json, os, re, sys

import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

ROOT = os.environ.get("AWT_ROOT", "/ssd/yanjc")
RAW = f"{ROOT}/Data/awlt/raw"
OUT = f"{ROOT}/Data/awlt"
IMG_DIR = f"{OUT}/images"

TOK = None
def get_tok():
    global TOK
    if TOK is None:
        from transformers import AutoTokenizer
        TOK = AutoTokenizer.from_pretrained(f"{ROOT}/models/Qwen2.5-VL-3B-Instruct", local_files_only=True)
    return TOK


def norm(x):
    return re.sub(r"\s+", " ", str(x)).strip()


def read_any(path):
    t = pq.read_table(path)
    if t.num_columns == 1 and str(t.column(0).type).startswith("struct"):
        t = t.column(0).flatten()
    return t


def save_img(b, dataset, name, max_side=1024):
    if not b:
        return None
    try:
        im = Image.open(__import__("io").BytesIO(b)).convert("RGB")
    except Exception:
        return None
    w, h = im.size
    if max(w, h) > max_side:
        s = max_side / max(w, h)
        im = im.resize((int(w * s), int(h * s)), Image.BILINEAR)
    d = f"{IMG_DIR}/{dataset}"
    os.makedirs(d, exist_ok=True)
    p = f"{d}/{name}.png"
    im.save(p, optimize=True)
    # Qwen2.5-VL: 每 28x28 patch 折成 2 个视觉 token（merge size 2）
    nt = max(1, (im.size[0] // 28) * (im.size[1] // 28) // 4)
    return os.path.relpath(p, OUT), nt


def images_for_chartqa(source_dir, pattern, prefix, idmap, dataset="chartqa_full"):
    """返回 {记录id: (图片路径, 图 token 数)}；id 规则与 build_mcq 必须一致"""
    import glob
    out = {}
    j = 0
    for f in sorted(glob.glob(f"{source_dir}/{pattern}")):
        t = read_any(f)
        for i in range(t.num_rows):
            row = {k: t.column(k)[i].as_py() for k in t.column_names}
            lab = row.get("label")
            lab = str(list(lab)[0]) if hasattr(lab, "__len__") and not isinstance(lab, str) else str(lab)
            if not lab.strip() or len(lab) > 40:
                continue
            b = row["image"].get("bytes") if isinstance(row.get("image"), dict) else None
            r = save_img(b, dataset, f"{prefix}-{j}")
            if r:
                out[f"{'chartqaf' if dataset == 'chartqa_full' else 'chartqa'}-{prefix}-{j}"] = r
            j += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["chartqa_full", "chartqa", "mmlu"])
    ap.add_argument("--tokenize", action="store_true", help="用 Qwen tokenizer 补真实 n_text_tokens")
    ap.add_argument("--skip-decode", action="store_true", help="不做解码，只复用 images/ 下已有文件")
    args = ap.parse_args()

    # 已有解好的图就跳过解码（32k 张已落盘，重解只会触发配额错误）
    # ---- 1. 把 chartqa_full 的图解出来 ----
    img_map = {}
    per = {}
    if args.skip_decode:
        print("[skip] 跳过解码，直接复用已有图片")
    elif "chartqa_full" in args.datasets:
        for pat, pre in (("train-*.parquet", "train"), ("val-*.parquet", "val"), ("test-*.parquet", "test")):
            m = images_for_chartqa(f"{RAW}/chartqa_full", pat, pre, None, "chartqa_full")
            img_map.update(m)
            print(f"[chartqa_full] {pre}: {len(m)} 张")
        print(f"[chartqa_full] 共 {len(img_map)} 张")
    if "chartqa" in args.datasets and not args.skip_decode:
        # lmms-lab 版：id 形如 chartqa-{split}-{i}，按同序解
        for split in ("train", "val", "test"):
            import glob
            k = 0
            for f in sorted(glob.glob(f"{RAW}/ChartQA/data/{split}-*.parquet")):
                t = read_any(f)
                for i in range(t.num_rows):
                    row = {c: t.column(c)[i].as_py() for c in t.column_names}
                    a = norm(row.get("answer", ""))
                    if not a or len(a) > 40:
                        continue
                    b = row["image"].get("bytes") if isinstance(row.get("image"), dict) else None
                    r = save_img(b, "chartqa", f"{split}-{k}")
                    if r:
                        img_map[f"chartqa-{split}-{k}"] = r
                    k += 1
        print(f"[chartqa] 共解出 {len(img_map)} 张")

    # 已解好的图直接复用（重跑不重复解码）
    done_dirs = {d: set(os.listdir(f"{IMG_DIR}/{d}")) for d in ("chartqa_full", "chartqa") if os.path.isdir(f"{IMG_DIR}/{d}")}

    # ---- 2. 回填 JSONL ----
    tok = get_tok() if args.tokenize else None
    if tok is not None:
        print(f"[tokenizer] {tok.name_or_path}")

    for name in ("train", "eval"):
        p = f"{OUT}/jsonl/{name}.jsonl"
        rows = [json.loads(l) for l in open(p)]
        n_img = n_tok = 0
        out = []
        print(f"[{name}] 开始处理 {len(rows)} 行", flush=True)
        for i, r in enumerate(rows):
            if tok is not None and i % 20000 == 0:
                print(f"  ... {i}/{len(rows)}", flush=True)
            m = re.match(r"^(chartqa|chartqaf)-([a-z]+)-(\d+)$", r["id"])
            if m and m.group(1) in ("chartqa", "chartqaf"):
                ddir = "chartqa" if m.group(1) == "chartqa" else "chartqa_full"
                fn = f"{m.group(2)}-{m.group(3)}.png"
                fp = f"{IMG_DIR}/{ddir}/{fn}"
                if fn in done_dirs.get(ddir, ()) and os.path.getsize(fp) > 0:
                    try:
                        with Image.open(fp) as im: sz = im.size
                        r["image"] = f"images/{ddir}/{fn}"
                        r["meta"]["n_image_tokens"] = max(1, (sz[0] // 28) * (sz[1] // 28) // 4)
                    except Exception:
                        r["meta"]["bad_image"] = True  # 零字节/截断，留给重解
                else:
                    r["meta"]["bad_image"] = True
            if r["dataset"] not in args.datasets:
                out.append(r); continue
            meta = r.setdefault("meta", {})
            if r["id"] in img_map:
                r["image"], meta["n_image_tokens"] = img_map[r["id"]]
                n_img += 1
            if tok is not None:
                txt = r["question"] + " " + " ".join(o["text"] for o in r["options"])
                meta["n_text_tokens"] = len(tok(txt, add_special_tokens=False)["input_ids"]) + 8
                n_tok += 1
            meta["n_image_tokens"] = meta.get("n_image_tokens", 0) if r["image"] else 0
            meta["n_total_tokens"] = meta.get("n_text_tokens", 0) + meta["n_image_tokens"]
            out.append(r)
        tmp = p + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            for r in out:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        # 备份后原子替换；任何异常都不会留下被截断的正式文件
        if os.path.exists(p) and os.path.getsize(p) > 0:
            import shutil, time
            shutil.copy2(p, f"{p}.bak-{time.strftime('%Y%m%d-%H%M%S')}")
        os.replace(tmp, p)
        print(f"[{name}] 回填图片 {n_img} 条、token {n_tok} 条 → {len(out)} 行")

    # ---- 3. 汇总 ----
    from collections import Counter
    for name in ("train", "eval"):
        rows = [json.loads(l) for l in open(f"{OUT}/jsonl/{name}.jsonl")]
        c = Counter(r["dataset"] for r in rows)
        tt = sum(r["meta"].get("n_total_tokens", 0) for r in rows)
        it = sum(r["meta"].get("n_image_tokens", 0) for r in rows)
        print(f"{name}: {len(rows)} 条 {dict(c)}  总token≈{tt/1e6:.2f}M 图像token≈{it/1e6:.2f}M ({100*it/max(1,tt):.0f}%)")


if __name__ == "__main__":
    main()
