#!/usr/bin/env python
"""build_extra.py —— C 方案：把 TextVQA / DocVQA 的自由问答转成 4 选 1，追加进训练集。

设计要点：
  * 只入训练集，不进评测集（评测集已固定，避免污染）
  * 干扰项从**同数据集其他题的答案**里采样，长度接近，避免"最长的就是答案"这种捷径
  * 与 build_mcq.py 共用 staging + 备份 + 原子替换，绝不截断正式文件
  * 图片按需解出，已存在则复用

用法：python build_extra.py [--limit-per-set 4000]
"""
import argparse, json, os, random, shutil, sys, time, re

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_mcq as B

rng = random.Random(20261123)
ROOT = B.OUT
JSONL = f"{ROOT}/jsonl"


def load_rows(dataset_dir, repo_name):
    """返回 [(question, answer, image_bytes)]，只读 train/validation"""
    import glob
    out = []
    for f in sorted(glob.glob(f"{dataset_dir}/**/*.parquet", recursive=True)):
        base = os.path.basename(f)
        if not (base.startswith("train") or base.startswith("validation")):
            continue
        df = B.rp(f)
        qcol = "question" if "question" in df.columns else ("query" if "query" in df.columns else None)
        acol = "answers" if "answers" in df.columns else ("answer" if "answer" in df.columns else None)
        if not qcol or not acol:
            print(f"  [skip] {base}: 找不到 question/answer 列 ({list(df.columns)[:6]})")
            continue
        for _, r in df.iterrows():
            a = r[acol]
            if hasattr(a, "__len__") and not isinstance(a, str):
                a = list(a)[0] if len(a) else ""
            a = B.norm(a)
            if not a or len(a) > 40:
                continue
            img = r.get("image")
            b = img.get("bytes") if isinstance(img, dict) else None
            out.append((B.norm(r[qcol]), a, b))
        print(f"  {base[:34]}: 累计 {len(out)}")
    return out


def build(dataset, repo_dir, limit):
    rows = load_rows(repo_dir, dataset)
    if limit and len(rows) > limit:
        rng.shuffle(rows)
        rows = rows[:limit]
    pool = [a for _, a, _ in rows]
    recs = []
    for i, (q, a, b) in enumerate(rows):
        distract = set()
        for _ in range(400):
            if len(distract) >= 3:
                break
            c = rng.choice(pool)
            if c.lower() != a.lower() and abs(len(c) - len(a)) <= max(6, len(a) // 2):
                distract.add(c)
        while len(distract) < 3:
            distract.add(str(rng.randint(0, 999)))
        texts = [a] + list(distract)[:3]
        rng.shuffle(texts)
        ai = texts.index(a)
        sv = B.save_img(b, dataset, f"{i}")
        img, ntok = (sv if sv else (None, 0))
        recs.append({
            "id": f"{dataset}-{i}", "question": q,
            "options": [{"label": B.LETTERS[k], "text": t} for k, t in enumerate(texts)],
            "image": img, "answer": B.LETTERS[ai],
            "meta": {"modality": "photo" if dataset == "textvqa" else "document",
                     "n_image_tokens": ntok},
        })
    print(f"[{dataset}] 生成 {len(recs)} 条")
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-per-set", type=int, default=6000, help="每个数据集最多取多少条（0=全部）")
    args = ap.parse_args()

    tr_path = f"{JSONL}/train.jsonl"
    stage = f"{JSONL}/.staging/train.jsonl"
    os.makedirs(f"{JSONL}/.staging", exist_ok=True)

    # 1) 现有内容 -> staging（只读原文件，绝不截断）
    with open(tr_path, "rb") as fi, open(stage, "wb") as fo:
        fo.write(fi.read())
    before = sum(1 for _ in open(stage))

    # 2) 逐个数据集追加
    jobs = [("textvqa", f"{B.RAW}/TextVQA"), ("docvqa", f"{B.RAW}/DocVQA")]
    for name, d in jobs:
        if not os.path.isdir(d):
            print(f"[skip] {name}: {d} 不存在")
            continue
        recs = build(name, d, args.limit_per_set)
        n = B.emit(recs, stage, name, "train")
        print(f"[ok] {name} +{n}")

    # 3) 备份 + 原子替换
    after = sum(1 for _ in open(stage))
    if after <= before:
        print("[keep] 无新增，不替换")
        return
    if os.path.exists(tr_path) and os.path.getsize(tr_path) > 0:
        bak = f"{tr_path}.bak-{time.strftime('%Y%m%d-%H%M%S')}"
        shutil.copy2(tr_path, bak)
        print(f"[backup] {os.path.basename(bak)}")
    os.replace(stage, tr_path)
    print(f"[commit] train.jsonl {before} -> {after}")


if __name__ == "__main__":
    main()
