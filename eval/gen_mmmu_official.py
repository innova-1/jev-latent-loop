#!/usr/bin/env python
"""gen_mmmu_official.py —— 极简生成脚本：只生成模型回答，不做任何解析或打分。

产物可直接被 MMMU 官方脚本读取：

    <out>/<Category>/output.json     # 每学科一个，list[dict]

每条包含官方 main_parse_and_eval.py 需要的字段：
    id, question_type, answer, response, all_choices, index2ans

题面与官方 run_llava.py 完全一致（configs/llava1.5.yaml）：
    MCQ : "{question}\n\n(A) ...\n(B) ...\n\nAnswer with the option's letter from the given choices directly."
    开放: "{question}\n\nAnswer the question using a single word or phrase."

模型输入格式为 Qwen2.5-VL 官方用法：processor.apply_chat_template + PIL 图，
add_generation_prompt=True，贪心解码。

生成后由官方脚本打分（本脚本不含任何评测逻辑）：
    cd /home/yanjc/MMMU/mmmu
    python main_parse_and_eval.py --path <out> --subject ALL

示例：
    CUDA_VISIBLE_DEVICES=6 python eval/gen_mmmu_official.py \
        --model Qwen2.5-VL-3B-Instruct --out /ssd/yanjc/results/mmmu_official/qwen25vl3b-val
"""
import argparse
import ast
import io
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor

from jev import patches
from jev.models import loader

from jev import paths

MCQ_INSTRUCTION = "Answer with the option's letter from the given choices directly."
OPEN_INSTRUCTION = "Answer the question using a single word or phrase."
# CoT 题面取自 MMMU-Pro 官方 prompts.yaml 的 standard/cot 条目
COT_INSTRUCTION = (
    "Answer the preceding multiple choice question. The last line of your response should be "
    "of the following format: 'Answer: $LETTER' (without quotes) where LETTER is one of options. "
    "Think step by step before answering."
)


def build_prompt(row: dict, mode: str = "direct") -> tuple[str, list[str], dict]:
    """返回 (prompt, all_choices, index2ans)。

    direct 模式与 MMMU 官方 configs/llava1.5.yaml 逐字一致：
        "{question}\\n{options}\\nAnswer with the option's letter from the given choices directly."
    cot 模式用 MMMU-Pro 官方 CoT 指令，解析仍交给官方 main_parse_and_eval.py。
    """
    # parquet 里 options 是字符串形式的 list（"['$6', '$7']"），官方脚本用 eval 还原
    raw = row["options"]
    options = ast.literal_eval(raw) if isinstance(raw, str) else list(raw)
    if row["question_type"] == "multiple-choice":
        letters = [chr(ord("A") + i) for i in range(len(options))]
        block = "".join(f"({L}) {opt}\n" for L, opt in zip(letters, options))
        instruction = COT_INSTRUCTION if mode == "cot" else MCQ_INSTRUCTION
        prompt = f"{row['question']}\n{block}\n{instruction}"
        return prompt, letters, dict(zip(letters, options))
    prompt = f"{row['question']}\n\n{OPEN_INSTRUCTION}"
    return prompt, [], {}


def load_images(row: dict) -> list[Image.Image]:
    """按 image_1..image_7 顺序取图；没有图返回空列表。"""
    imgs = []
    for i in range(1, 8):
        blob = row.get(f"image_{i}")
        if blob is None:
            continue
        try:
            imgs.append(Image.open(io.BytesIO(blob["bytes"])).convert("RGB"))
        except Exception as e:
            print(f"[warn] {row['id']} image_{i} 解码失败: {e}", flush=True)
    return imgs


def build_inputs(processor, messages):
    """官方用法优先：apply_chat_template(tokenize=True, return_dict=True) 一步得到模型输入。

    Qwen3-VL 的官方 snippet 用这条路径；Qwen2.5-VL 走 process_vision_info + processor(text, images)。
    """
    try:
        return processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        )
    except Exception:
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        return processor(text=[text], images=image_inputs, videos=video_inputs,
                         return_tensors="pt", padding=True)


def generate(model, processor, prompt: str, images: list, max_new_tokens: int,
             greedy: bool, device: str) -> str:
    messages = [{"role": "user", "content": [{"type": "image", "image": im} for im in images]
                 + [{"type": "text", "text": prompt}]}]
    inputs = build_inputs(processor, messages).to(device)
    kwargs = dict(max_new_tokens=max_new_tokens, repetition_penalty=1.0)
    if greedy:
        kwargs["do_sample"] = False
    else:
        # 官方 VL 推荐超参；presence_penalty 本版本 generate 不直接接受，用 logits processor 实现
        kwargs.update(do_sample=True, temperature=0.7, top_p=0.8, top_k=20)
        try:
            from transformers.generation.logits_process import PresencePenaltyLogitsProcessor
            kwargs["logits_processor"] = [PresencePenaltyLogitsProcessor(1.5)]
        except Exception:
            pass
    with torch.inference_mode():
        out = model.generate(**inputs, **kwargs)
    return processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]


def merge_shards(out_root: Path) -> None:
    """把各分片的 output.shard*.json 合并成官方脚本要的 output.json（按原始顺序）。"""
    for subj_dir in sorted(p for p in out_root.iterdir() if p.is_dir()):
        parts = sorted(subj_dir.glob("output.shard*.json"))
        if not parts:
            continue
        recs = []
        for p in parts:
            recs += json.load(open(p, encoding="utf-8"))
        recs.sort(key=lambda r: r.get("order", 0))
        for r in recs:
            r.pop("order", None)
        with open(subj_dir / "output.json", "w", encoding="utf-8") as f:
            json.dump(recs, f, ensure_ascii=False, indent=1)
        print(f"[merge] {subj_dir.name}: {len(recs)} 条 <- {len(parts)} 个分片", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen2.5-VL-3B-Instruct", help="models/ 下的名字或绝对路径")
    ap.add_argument("--data-dir", default=str(paths.RAW / "mmmu_official"), help="官方 parquet 目录")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--subjects", nargs="*", default=None, help="学科目录名；空 = 全部")
    ap.add_argument("--out", default=str(paths.RESULTS.parent / "mmmu_official" / "run"))
    ap.add_argument("--limit-per-subject", type=int, default=0, help="每学科只跑前 N 条（0=全部）")
    ap.add_argument("--mode", default="direct", choices=["direct", "cot"],
                    help="direct=官方直接回答题面；cot=官方 CoT 题面（先推理，末行 Answer: X）")
    ap.add_argument("--max-new-tokens", type=int, default=2048,
                    help="默认 direct=32，cot=512")
    ap.add_argument("--greedy", action="store_true", default=False, help="贪心；默认按官方 VL 超参采样")
    ap.add_argument("--sample", dest="greedy", action="store_false", help="（默认）官方采样超参")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--shards", type=int, default=1, help="总分片数 = 使用几张卡")
    ap.add_argument("--shard", type=int, default=0, help="本进程负责的分片编号（0..shards-1）")
    ap.add_argument("--merge", action="store_true", help="只合并各分片，不跑模型")
    args = ap.parse_args()
    if args.max_new_tokens is None:
        args.max_new_tokens = 512 if args.mode == "cot" else 32
    if not (0 <= args.shard < args.shards):
        raise SystemExit(f"--shard 必须在 [0, {args.shards}) 内")

    if args.merge:
        merge_shards(Path(args.out))
        return 0

    model_path = paths.model_path(args.model)
    # 与官方用法一致：使用 slow image processor（fast 版重采样实现不同）
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True, use_fast=False)
    # 按 config.json 的 model_type 选择模型类（Qwen2.5-VL / Qwen3-VL / Gemma3）
    # Qwen3-VL 的视觉 patch 嵌入在 bf16 下走极慢的 Conv3d 路径（约 32 ms/token），
    # 换成等价的矩阵乘后快数千倍；只影响速度，数值差 1 个 bf16 ulp。
    if loader.model_type(model_path).startswith("qwen3_vl"):
        patches.apply_qwen3vl_patch_embed()
        print("[patch] Qwen3-VL patch_embed -> F.linear", flush=True)

    model_cls = loader.model_class(model_path)
    model = model_cls.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map={"": args.device}, local_files_only=True
    ).eval()

    data_dir = Path(args.data_dir)
    subjects = args.subjects or sorted(p.name for p in data_dir.iterdir() if p.is_dir())
    out_root = Path(args.out)
    t_all = time.time()
    order = 0          # 全局序号：分片轮转与合并排序都用它

    for subject in subjects:
        pq = data_dir / subject / f"{args.split}-00000-of-00001.parquet"
        if not pq.exists():
            print(f"[skip] {subject}: 找不到 {pq}", flush=True)
            continue
        df = pd.read_parquet(pq)
        if args.limit_per_subject:
            df = df.head(args.limit_per_subject)

        records, t0 = [], time.time()
        for _, row in df.iterrows():
            idx = order
            order += 1
            # 按全局序号轮转分片：题目之间独立，多进程写互不干扰
            if args.shards > 1 and idx % args.shards != args.shard:
                continue
            row = row.to_dict()
            prompt, all_choices, index2ans = build_prompt(row, args.mode)
            images = load_images(row)
            response = generate(model, processor, prompt, images,
                                args.max_new_tokens, args.greedy, args.device)
            records.append({
                "id": row["id"],
                "question_type": row["question_type"],
                "answer": row["answer"],          # MCQ 为字母；开放题为文本
                "response": response,
                "all_choices": all_choices,
                "index2ans": index2ans,
                "order": idx,                     # 合并时按原顺序排回
            })

        if not records:
            continue
        out_dir = out_root / subject
        out_dir.mkdir(parents=True, exist_ok=True)
        name = "output.json" if args.shards == 1 else f"output.shard{args.shard}.json"
        with open(out_dir / name, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=1)
        print(f"[{subject}] {len(records)} 条，{time.time()-t0:.0f}s -> {out_dir/name}", flush=True)

    print(f"全部完成，{time.time()-t_all:.0f}s，输出目录 {out_root}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
