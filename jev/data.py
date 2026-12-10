"""data.py —— 数据读取、图像预处理、选项打乱、灰图、collate。

训练与评测共用同一套预处理（同一个 --max-pixels），避免旧脚本里"训练 512 token、评测原图"的口径不一致。
本模块不写任何数据文件：打乱选项、灰图、dev 切分都只发生在内存里。
"""
from __future__ import annotations
import json, random
from pathlib import Path

from PIL import Image

from . import paths
from .prompts import LETTERS, build_prompt

PIXEL_UNIT = 28 * 28           # Qwen-VL 系列一个视觉 token 对应 28x28 像素
DEFAULT_MAX_IMG_TOKENS = 512   # 默认视觉 token 上限（ADR-036）


def max_pixels_from_tokens(n_tokens: int | None) -> int | None:
    return None if not n_tokens else int(n_tokens) * PIXEL_UNIT


def load_jsonl(path, limit: int = 0) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def fit_pixels(im: Image.Image, max_pixels: int | None) -> Image.Image:
    """按像素预算等比缩小（只缩不放）。max_pixels 为 None 表示保持原图。"""
    if not max_pixels:
        return im
    w, h = im.size
    if w * h <= max_pixels:
        return im
    s = (max_pixels / (w * h)) ** 0.5
    return im.resize((max(28, int(w * s)), max(28, int(h * s))), Image.BILINEAR)


def load_image(rec: dict, max_pixels: int | None = None, mode: str = "real"):
    """mode: real 原图 | gray 同尺寸灰图（保持视觉 token 数，ADR-018 反事实）| none 不给图。

    记录无图或读取失败时返回 None。
    """
    if mode == "none" or not rec.get("image"):
        return None
    try:
        im = Image.open(paths.DATA / rec["image"]).convert("RGB")
    except Exception:
        return None
    im = fit_pixels(im, max_pixels)
    if mode == "gray":
        return Image.new("RGB", im.size, (127, 127, 127))
    return im


def shuffle_options(rec: dict, seed: int) -> dict:
    """随机重排选项文字并按 A,B,C… 重新编号，答案随之映射。

    仅用于评测时的位置偏置检验（B4），不改任何文件；选项文字原样保留。
    """
    rng = random.Random(f"{seed}-{rec['id']}")
    labels = [o["label"] for o in rec["options"]]
    texts = [o["text"] for o in rec["options"]]
    gold_i = labels.index(rec["answer"])
    perm = list(range(len(texts)))
    rng.shuffle(perm)
    new = dict(rec)
    new["options"] = [{"label": labels[j], "text": texts[p]} for j, p in enumerate(perm)]
    new["answer"] = labels[perm.index(gold_i)]
    new["orig_answer"] = rec["answer"]
    return new


def split_dev(rows: list[dict], frac: float, seed: int = 0):
    """按固定种子在内存里切 dev，不动原文件。frac=0 时 dev 为空。"""
    if frac <= 0:
        return list(rows), []
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    n_dev = max(1, int(len(rows) * frac))
    dev = set(idx[:n_dev])
    return [r for i, r in enumerate(rows) if i not in dev], [r for i, r in enumerate(rows) if i in dev]


def letter_ids(tok) -> tuple[dict, dict]:
    """返回 ({字母: 训练目标 id}, {字母: [所有单 token 形式]})。

    "Answer:" 之后模型几乎不给裸字母概率，但给带前导空格的形式（旧实测），
    因此训练目标取带空格形式；评测对两种形式做 logsumexp。
    """
    target, forms_all = {}, {}
    for L in LETTERS:
        forms = []
        for cand in (" " + L, L):
            got = tok.encode(cand, add_special_tokens=False)
            if len(got) == 1 and got[0] not in forms:
                forms.append(got[0])
        forms_all[L] = forms
        if forms:
            target[L] = forms[0]
    return target, forms_all


def collate(proc, recs: list[dict], style: str = "fig_letter", max_pixels: int | None = None,
            image_mode: str = "real", img_cache: dict | None = None):
    """把一批记录编码成模型输入。要求 proc.tokenizer.padding_side == "left"。

    img_cache: {rec["id"]: PIL 图}，命中则跳过读盘（预解码用，键是记录 id 而不是下标，
    避免旧脚本里"预解码下标与打乱后下标不一致"的问题）。
    返回 (inputs, has_image 列表)。
    """
    texts, images, has_img = [], [], []
    for rec in recs:
        if img_cache is not None and image_mode == "real" and rec["id"] in img_cache:
            img = img_cache[rec["id"]]
        else:
            img = load_image(rec, max_pixels, image_mode)
        has_img.append(img is not None)
        texts.append(build_prompt(proc, rec, style, with_image=img is not None))
        if img is not None:
            images.append(img)
    inp = proc(text=texts, images=images or None, return_tensors="pt", padding=True)
    return inp, has_img
