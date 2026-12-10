#!/usr/bin/env python
"""build_mcq.py —— 把 5 个公开集统一成同一份 MCQ JSONL（含图片落盘）。

产物（默认 $AWT_ROOT/Data/awlt）：
  images/<dataset>/<id>.png     # 从 parquet 的 bytes 解出
  jsonl/train.jsonl             # MMLU-aux + ScienceQA-train + ai2d-train + ChartQA-train
  jsonl/eval.jsonl              # MMMU-val + ScienceQA-test + ai2d-test + ChartQA-test + MMLU-test
  jsonl/stats.json

schema（每行）：
  {"id","dataset","split","question","options":[{"label","text"}],"image","answer","meta":{...}}
"""
import argparse, io, json, os, random, re, sys
from collections import Counter

import pandas as pd
from PIL import Image

ROOT = os.environ.get("AWT_ROOT", "/ssd/yanjc")
RAW = f"{ROOT}/Data/awlt/raw"
OUT = f"{ROOT}/Data/awlt"
IMG = f"{OUT}/images"
LETTERS = [chr(ord('A') + i) for i in range(24)]
STATS = {"lt2_options": 0}
rng = random.Random(20261123)


def rp(path, cols=None):
    """读 parquet，统一展平各种嵌套包装。
    - mmlu auxiliary_train: 整表包在 struct 列 train 里
    - pyarrow 展平后有时变成 list<struct>，再摊一次
    pyarrow 对嵌套 list 的列裁剪会报 ArrowInvalid，失败就整表读。"""
    import pyarrow.parquet as pq
    try:
        t = pq.read_table(path, columns=cols) if cols else pq.read_table(path)
    except Exception:
        t = pq.read_table(path)
    df = t.to_pandas()
    for _ in range(3):  # 最多摊三层
        if df.shape[1] == 1 and isinstance(df.iloc[0, 0], dict):
            df = pd.DataFrame(df.iloc[:, 0].tolist()); continue
        if df.shape[1] == 1 and isinstance(df.iloc[0, 0], list):
            df = pd.DataFrame([x for row in df.iloc[:, 0] for x in row]); continue
        break
    if cols and all(c in df.columns for c in cols):
        df = df[cols]
    return df


# 固定来源标识：两个 ChartQA 视作两个数据集
SOURCES = {
    "mmlu": "cais/mmlu",
    "scienceqa": "derek-thomas/ScienceQA",
    "ai2d": "lmms-lab/ai2d",
    "chartqa": "lmms-lab/ChartQA",              # 只有 test，自由问答
    "chartqa_full": "HuggingFaceM4/ChartQA",    # train/val/test，label 是列表
    "mmmu_official": "MMMU/MMMU",
    "mind2web": "osunlp/Mind2Web",
}


def add_tokens(rows, tok=None, n_image_tokens=None):
    """补 token 统计：n_text_tokens / n_image_tokens / n_total_tokens"""
    for r in rows:
        if tok is not None:
            txt = r["question"] + " " + " ".join(o["text"] for o in r["options"])
            r["meta"]["n_text_tokens"] = len(tok(txt, add_special_tokens=False)["input_ids"]) + 8
        else:
            r["meta"].setdefault("n_text_tokens", max(1, len(r["question"]) // 4))
        r["meta"]["n_image_tokens"] = (n_image_tokens or 0) if r["image"] else 0
        r["meta"]["n_total_tokens"] = r["meta"]["n_text_tokens"] + r["meta"]["n_image_tokens"]
    return rows


def img_tokens(size):
    """Qwen2.5-VL: merge_size=2，每 28x28 patch 折 2 个 token"""
    w, h = size
    return max(1, (w // 28) * (h // 28) // 4)



def retry_io(fn, tries=12, base=5):
    """NFS 服务端会间歇性返回 ENOSPC（共享盘被别的用户瞬时写满）。
    这里对写操作做指数退避重试，避免一次抖动就让整轮转换白跑。"""
    import errno as _errno, time as _time
    for i in range(tries):
        try:
            return fn()
        except OSError as e:
            if e.errno != _errno.ENOSPC or i == tries - 1:
                raise
            wait = min(base * (2 ** i), 120)
            print(f"[retry] ENOSPC，{wait}s 后重试 ({i+1}/{tries})", flush=True)
            _time.sleep(wait)


def copy_with_retry(src, dst):
    def _cp():
        import shutil
        tmp = dst + ".copying"
        with open(src, "rb") as fi, open(tmp, "wb") as fo:
            while True:
                chunk = fi.read(8 << 20)
                if not chunk:
                    break
                fo.write(chunk)
        os.replace(tmp, dst)
    return retry_io(_cp)

def save_img(b, dataset, name, max_side=1024):
    """bytes -> png。已存在且非空则直接复用（重建时省掉重复解码）。
    写入先落 .tmp 再 os.replace，避免半截文件。"""
    d = f"{IMG}/{dataset}"
    p = os.path.join(d, f"{name}.png")
    if os.path.exists(p) and os.path.getsize(p) > 0:
        try:
            with Image.open(p) as im:
                return os.path.relpath(p, OUT), img_tokens(im.size)
        except Exception:
            pass  # 损坏则重写
    if not b:
        return None
    try:
        im = Image.open(io.BytesIO(b)).convert("RGB")
    except Exception:
        return None
    w, h = im.size
    if max(w, h) > max_side:
        sc = max_side / max(w, h)
        im = im.resize((int(w * sc), int(h * sc)), Image.BILINEAR)
    def _write():
        os.makedirs(d, exist_ok=True)
        tmp = p + ".tmp"
        im.save(tmp, format="PNG", compress_level=1)   # optimize=True 慢 3-5 倍
        os.replace(tmp, p)
    try:
        retry_io(_write)   # 共享盘会瞬时 ENOSPC，退避重试
    except OSError as e:
        print(f"[imgfail] {p} size={im.size} 模式={im.mode} err={e}", flush=True)
        raise
    return os.path.relpath(p, OUT), img_tokens(im.size)


def norm(x):
    return re.sub(r"\s+", " ", str(x)).strip()


def to_options(texts, answer_idx):
    """把选项列表规整成 {label,text} 并返回答案 label。

    去重规则：只合并**完全一致**的文本（区分大小写）。
    ScienceQA 有一类题专门考大小写（'Dear Pablo,' vs 'dear Pablo,'），
    用 lower() 去重会把考点吃掉——官方内容不做任何语义改写。
    """
    seen, keep = set(), []
    for i, t in enumerate(texts):
        t = norm(t)
        if not t or t in seen:
            continue
        seen.add(t)
        keep.append((i, t))
    if answer_idx not in [i for i, _ in keep]:
        return None
    lab = {i: LETTERS[k] for k, (i, _) in enumerate(keep)}
    opts = [{"label": LETTERS[k], "text": t} for k, (i, t) in enumerate(keep)]
    if len(opts) < 2:
        STATS["lt2_options"] += 1
    return opts, lab[answer_idx]


def emit(rows, out, dataset, split):
    with open(out, "a", encoding="utf-8") as f:
        for r in rows:
            r["dataset"], r["split"] = dataset, split
            r.setdefault("meta", {})["source_repo"] = SOURCES.get(dataset, "unknown")
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows)


# ---------------- 各数据集 ----------------
def build_mmlu(evalset):
    rows_train, rows_eval = [], []
    base = f"{RAW}/mmlu"
    aux = f"{base}/auxiliary_train/train-00000-of-00001.parquet"
    if os.path.exists(aux):
        df = rp(aux, ["question", "choices", "answer"])
        for i, r in df.iterrows():
            o = to_options(list(r["choices"]), int(r["answer"]))
            if not o: continue
            rows_train.append({"id": f"mmlu-aux-{i}", "question": norm(r["question"]),
                               "options": o[0], "image": None, "answer": o[1],
                               "meta": {"modality": "text", "subject": "aux"}})
    for sub in sorted(os.listdir(base)):
        d = f"{base}/{sub}"
        if not os.path.isdir(d) or sub in ("all", "auxiliary_train"):
            continue
        f = f"{d}/test-00000-of-00001.parquet"
        if not os.path.exists(f): continue
        df = rp(f, ["question", "choices", "answer"])
        for i, r in df.iterrows():
            o = to_options(list(r["choices"]), int(r["answer"]))
            if not o: continue
            rows_eval.append({"id": f"mmlu-{sub}-{i}", "question": norm(r["question"]),
                              "options": o[0], "image": None, "answer": o[1],
                              "meta": {"modality": "text", "subject": sub}})
            evalset["mmlu"] = evalset.get("mmlu", 0) + 1
    return rows_train, rows_eval


def build_scienceqa(evalset, inject_lecture=True):
    tr, ev = [], []
    for split, bucket in (("train", tr), ("test", ev), ("validation", ev)):
        f = f"{RAW}/ScienceQA/data/{split}-00000-of-00001.parquet"
        if not os.path.exists(f):
            import glob
            cand = glob.glob(f"{RAW}/ScienceQA/data/{split}-*.parquet")
            if not cand: continue
            f = cand[0]
        df = rp(f, ["image", "question", "choices", "answer", "lecture"])
        for i, r in df.iterrows():
            o = to_options(list(r["choices"]), int(r["answer"]))
            if not o: continue
            q = norm(r["question"])
            if inject_lecture:
                lec = norm(r["lecture"])[:400] if isinstance(r["lecture"], str) else ""
                if lec: q = f"Context: {lec}\nQuestion: {q}"
            img, ntok = None, 0
            if r["image"] is not None and isinstance(r["image"], dict):
                sv = save_img(r["image"].get("bytes"), "scienceqa", f"{split}-{i}")
                img, ntok = (sv if sv else (None, 0))
            bucket.append({"id": f"sqa-{split}-{i}", "question": q, "options": o[0],
                           "image": img, "answer": o[1],
                           "meta": {"modality": "diagram" if img else "text",
                                    "n_image_tokens": ntok, "split_hint": split}})
            if split != "train": evalset["scienceqa"] = evalset.get("scienceqa", 0) + 1
    return tr, ev


def build_ai2d(evalset):
    tr, ev = [], []
    import glob
    for split, bucket in (("train", tr), ("test", ev)):
        for f in sorted(glob.glob(f"{RAW}/ai2d/data/{split}-*.parquet")):
            df = rp(f, ["question", "options", "answer", "image"])
            for i, r in df.iterrows():
                opts_raw = list(r["options"])
                # ai2d 的 options 是字母，answer 是索引字符串
                try:
                    ai = int(r["answer"])
                except Exception:
                    continue
                o = to_options([f"option {k}" for k in range(len(opts_raw))], ai)
                if not o: continue
                img, ntok = None, 0
                if isinstance(r["image"], dict):
                    sv = save_img(r["image"].get("bytes"), "ai2d", f"{split}-{len(bucket)}")
                    img, ntok = (sv if sv else (None, 0))
                bucket.append({"id": f"ai2d-{split}-{len(bucket)}", "question": norm(r["question"]),
                               "options": o[0], "image": img, "answer": o[1],
                               "meta": {"modality": "diagram" if img else "text",
                                        "n_image_tokens": ntok, "raw_options": [norm(x) for x in opts_raw][:6]}})
                if split != "train": evalset["ai2d"] = evalset.get("ai2d", 0) + 1
    return tr, ev


def build_chartqa(evalset):
    """ChartQA 是自由问答 -> 转 4 选 1：正确 + 3 个同类题答案作干扰项"""
    import glob
    out = {}
    for split in ("train", "val", "test"):
        fs = sorted(glob.glob(f"{RAW}/ChartQA/data/{split}-*.parquet"))
        rows, pool = [], []
        for f in fs:
            df = rp(f, ["question", "answer", "image"])
            for i, r in df.iterrows():
                a = norm(r["answer"])
                if not a or len(a) > 40: continue
                img, ntok = None, 0
                if isinstance(r["image"], dict):
                    sv = save_img(r["image"].get("bytes"), "chartqa", f"{split}-{len(rows)}")
                    img, ntok = (sv if sv else (None, 0))
                rows.append({"q": norm(r["question"]), "a": a, "img": img})
                pool.append(a)
        out[split] = (rows, pool)
    tr_rows, ev_rows = [], []
    for split, (rows, pool) in out.items():
        for i, r in enumerate(rows):
            distract = set()
            for _ in range(200):
                if len(distract) >= 3: break
                c = rng.choice(pool)
                if c.lower() != r["a"].lower() and abs(len(c) - len(r["a"])) <= max(6, len(r["a"])):
                    distract.add(c)
            while len(distract) < 3:
                distract.add(str(rng.randint(0, 99)))
            texts = [r["a"]] + list(distract)[:3]
            rng.shuffle(texts)
            ai = texts.index(r["a"])
            bucket = tr_rows if split == "train" else ev_rows
            bucket.append({"id": f"chartqa-{split}-{i}", "question": r["q"],
                           "options": [{"label": LETTERS[k], "text": t} for k, t in enumerate(texts)],
                           "image": r["img"], "answer": LETTERS[ai],
                           "meta": {"modality": "chart", "n_image_tokens": ntok}})
            if split != "train": evalset["chartqa"] = evalset.get("chartqa", 0) + 1
    return tr_rows, ev_rows


def build_chartqa_full(evalset, tok=None):
    """HuggingFaceM4/ChartQA：query/label(list)/human_or_machine；train+val 入训练，test 入评测"""
    import glob
    rows_by = {}
    for split, glob_pat in (("train", f"{RAW}/chartqa_full/train-*.parquet"),
                            ("val", f"{RAW}/chartqa_full/val-*.parquet"),
                            ("test", f"{RAW}/chartqa_full/test-*.parquet")):
        fs = sorted(glob.glob(glob_pat))
        if not fs:
            continue
        df = pd.concat([rp(f) for f in fs], ignore_index=True)
        rows_by[split] = (df, [])
    tr, ev = [], []
    for split, (df, _) in rows_by.items():
        pool = []
        for _, r in df.iterrows():
            lab = r["label"]
            lab = str(list(lab)[0]) if hasattr(lab, "__len__") and not isinstance(lab, str) else str(lab)
            if not lab.strip() or len(lab) > 40:
                continue
            pool.append((norm(r["query"]), lab.strip()))
        ans_pool = [a for _, a in pool]
        for j, (q, a) in enumerate(pool):
            distract = set()
            for _ in range(300):
                if len(distract) >= 3: break
                c = rng.choice(ans_pool)
                if c.lower() != a.lower() and abs(len(c) - len(a)) <= max(6, len(a)):
                    distract.add(c)
            while len(distract) < 3:
                distract.add(str(rng.randint(0, 99)))
            texts = [a] + list(distract)[:3]
            rng.shuffle(texts)
            ai = texts.index(a)
            rec = {"id": f"chartqaf-{split}-{j}", "question": q,
                   "options": [{"label": LETTERS[k], "text": t} for k, t in enumerate(texts)],
                   "image": None, "answer": LETTERS[ai],
                   "meta": {"modality": "chart", "orig_split": split,
                            "human_or_machine": int(df.iloc[j].get("human_or_machine", -1))
                            if j < len(df) else -1}}
            (tr if split != "test" else ev).append(rec)
        evalset["chartqa_full"] = evalset.get("chartqa_full", 0) + len(ev)
    print(f"    chartqa_full: train+val={len(tr)} test={len(ev)}（图片在第二阶段解）")
    return tr, ev


def build_mmmu_official(evalset):
    """官方 MMMU/MMMU：dev+test -> train，validation -> eval；只保留 multiple-choice。
    与 lmms-lab 版完全隔离：dataset 名不同（mmmu_official），图片目录不同。"""
    import glob
    tr, ev = [], []
    for f in sorted(glob.glob(f"{RAW}/mmmu_official/**/*.parquet", recursive=True)):
        if "-00000-of" not in f:      # 只认标准分片名，避开手工副本
            continue
        split = os.path.basename(f).split("-")[0]
        subj = os.path.basename(os.path.dirname(f))
        df = rp(f)
        for i, r in df.iterrows():
            if str(r.get("question_type", "")).lower() != "multiple-choice":
                continue
            try:
                texts = eval(r["options"]) if isinstance(r["options"], str) else list(r["options"])
                ans = str(r["answer"]).strip()
            except Exception:
                continue
            if not ans.isalpha() or len(ans) != 1:
                continue
            o = to_options(texts, LETTERS.index(ans))
            if not o:
                continue
            img, ntok = None, 0
            for k in range(1, 8):
                b = r.get(f"image_{k}")
                if isinstance(b, dict) and b.get("bytes"):
                    sv = save_img(b["bytes"], "mmmu_official", f"{subj}-{split}-{i}-{k}")
                    img, ntok = (sv if sv else (None, 0))
                    break
            rec = {"id": f"mmmu-{r['id']}", "question": norm(r["question"]),
                   "options": o[0], "image": img, "answer": o[1],
                   "meta": {"modality": "diagram" if img else "text",
                            "n_image_tokens": ntok, "subject": subj,
                            "orig_split": split,
                            "difficulty": str(r.get("topic_difficulty", ""))[:20]}}
            (tr if split in ("dev", "test") else ev).append(rec)
        print(f"    {subj}/{split}: 累计 train={len(tr)} eval={len(ev)}", flush=True)
    evalset["mmmu_official"] = len(ev)
    return tr, ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="只跑某个数据集")
    ap.add_argument("--max-per-set", type=int, default=0, help="每集评测上限（0=不限）")
    ap.add_argument("--append", action="store_true", help="追加而不是覆盖（配合 --only 重跑单个数据集）")
    ap.add_argument("--no-lecture-eval", action="store_true",
                    help="ScienceQA 的 lecture 只注入训练集，评测保持原题面（推荐）")
    args = ap.parse_args()

    os.makedirs(IMG, exist_ok=True)
    JSONL = f"{OUT}/jsonl"
    os.makedirs(JSONL, exist_ok=True)

    # ===== 安全写入：一律先写 staging，全部成功后才原子替换 =====
    # 绝不在开始时截断正式文件（上一轮 train.jsonl 被清空就是这么来的）
    STAGE = f"{JSONL}/.staging"
    os.makedirs(STAGE, exist_ok=True)
    tr_path, ev_path = f"{JSONL}/train.jsonl", f"{JSONL}/eval.jsonl"
    tr_stage, ev_stage = f"{STAGE}/train.jsonl", f"{STAGE}/eval.jsonl"

    if args.append:
        # 追加模式：先把现有内容复制到 staging，再往后写
        for src, dst in ((tr_path, tr_stage), (ev_path, ev_stage)):
            if os.path.exists(src) and os.path.getsize(src) > 0:
                copy_with_retry(src, dst)
    else:
        for p in (tr_stage, ev_stage):
            open(p, "w").close()

    evalset, report, skipped = {}, {}, []
    builders = [("mmlu", build_mmlu), ("scienceqa", build_scienceqa),
                ("ai2d", build_ai2d), ("chartqa", build_chartqa),
                ("chartqa_full", build_chartqa_full), ("mmmu_official", build_mmmu_official)]
    for name, fn in builders:
        if args.only and name != args.only:
            continue
        kw = {}
        if name == "scienceqa":
            kw["inject_lecture"] = not args.no_lecture_eval
        try:
            tr, ev = fn(evalset, **kw)
        except Exception as e:
            print(f"[skip] {name}: {type(e).__name__}: {e}")
            skipped.append(name)
            continue
        if args.max_per_set and len(ev) > args.max_per_set:
            rng.shuffle(ev); ev = ev[: args.max_per_set]
        n1 = emit(tr, tr_stage, name, "train") if tr else 0
        n2 = emit(ev, ev_stage, name, "eval") if ev else 0
        report[name] = {"train": n1, "eval": n2}
        print(f"[ok] {name:11} train={n1:6d}  eval={n2:5d}")

    # ===== 有任何数据集被跳过 -> 整体不提交，避免"残缺数据覆盖完整数据" =====
    if skipped:
        print(f"[abort] 以下数据集转换失败: {skipped}")
        print("[abort] 不提交，磁盘上保留上一版完整数据；staging 留在 jsonl/.staging/ 供排查")
        print(json.dumps({"counts": report, "skipped": skipped, "committed": {}}, indent=2, ensure_ascii=False))
        return

    # ===== 全部成功后才提交：先备份，再原子替换 =====
    import shutil, time
    stamp = time.strftime("%Y%m%d-%H%M%S")
    committed = {}
    for stage, final in ((tr_stage, tr_path), (ev_stage, ev_path)):
        if not os.path.exists(stage) or os.path.getsize(stage) == 0:
            print(f"[keep] {final} 本轮未产出内容，保持原样")
            continue
        n = sum(1 for _ in open(stage))
        if os.path.exists(final) and os.path.getsize(final) > 0:
            bak = f"{final}.bak-{stamp}"
            copy_with_retry(final, bak)
            print(f"[backup] {os.path.basename(final)} -> {os.path.basename(bak)}")
        retry_io(lambda: os.replace(stage, final))   # 原子替换，中途不会出现空文件
        committed[os.path.basename(final)] = n

    # 统计（只描述已提交的文件）
    stats = {"counts": report, "committed": committed,
             "images": sum(len(fs) for _, _, fs in os.walk(IMG)),
             "eval_by_dataset": evalset, "finished_at": stamp}
    tmp = f"{OUT}/jsonl/stats.json.tmp"
    with open(tmp, "w") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    os.replace(tmp, f"{OUT}/jsonl/stats.json")
    print(f"[warn] 去重后仍 <2 选项的记录: {STATS['lt2_options']}（应为 0）")
    print(json.dumps(stats, indent=2, ensure_ascii=False)[:600])


if __name__ == "__main__":
    main()
