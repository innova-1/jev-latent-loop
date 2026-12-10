#!/usr/bin/env python
"""prepare_mmmu_train.py —— 从官方 MMMU test split 生成决策式训练集

只读 raw/mmmu_official/*/test-*.parquet，只保留 multiple-choice，图片复用 images/mmmu_official/。
产物：Data/awlt/jsonl/train_mmmu_test.jsonl

不修改任何已有文件；写临时文件再原子替换。
"""
import json, os, sys, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_mcq as B

OUT_PATH = f"{B.OUT}/jsonl/train_mmmu_test.jsonl"


def main():
    files = sorted(glob.glob(f"{B.RAW}/mmmu_official/*/test-00000-of-*.parquet"))
    print(f"test 分片: {len(files)}", flush=True)
    rows = []
    for n, f in enumerate(files, 1):
        subj = os.path.basename(os.path.dirname(f))
        df = B.rp(f)
        for i, r in df.iterrows():
            if str(r.get("question_type", "")).lower() != "multiple-choice":
                continue
            try:
                texts = eval(r["options"]) if isinstance(r["options"], str) else list(r["options"])
                ans = str(r["answer"]).strip()
                o = B.to_options(texts, B.LETTERS.index(ans))
            except Exception:
                continue
            if not o:
                continue
            # 图片已在之前的转换中解过，按同一规则取路径
            img, ntok = None, 0
            for k in range(1, 8):
                b = r.get(f"image_{k}")
                if isinstance(b, dict) and b.get("bytes"):
                    sv = B.save_img(b["bytes"], "mmmu_official", f"{subj}-test-{i}-{k}")
                    img, ntok = (sv if sv else (None, 0))
                    break
            rows.append({
                "id": f"mmmu-{r['id']}", "dataset": "mmmu_official", "split": "train",
                "question": B.norm(r["question"]), "options": o[0], "image": img,
                "answer": o[1],
                "meta": {"modality": "diagram" if img else "text",
                         "n_image_tokens": ntok, "subject": subj,
                         "source_repo": "MMMU/MMMU", "orig_split": "test"},
            })
        if n % 10 == 0:
            print(f"  {n}/{len(files)} 累计 {len(rows)}", flush=True)

    tmp = OUT_PATH + ".tmp"
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, OUT_PATH)
    print(f"写出 {len(rows)} 条 -> {OUT_PATH}")
    # 抽查
    miss = sum(1 for r in rows if r["image"] and not os.path.exists(os.path.join(B.OUT, r["image"])))
    print(f"图片缺失 {miss} 条；带图 {sum(1 for r in rows if r['image'])} 条")
    from collections import Counter
    print("科目分布 top5:", Counter(r["meta"]["subject"] for r in rows).most_common(5))


if __name__ == "__main__":
    main()
