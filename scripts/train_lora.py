#!/usr/bin/env python
"""train_lora.py —— 决策式 LoRA 训练（E1 SFT / E2 PPLT）

统一入口：
  --mode sft    在 Answer: 位置算 CE（E1）
  --mode pplt   在 Answer: 与 K 个 <slot> 之后的位置算 CE（E2，selection 注入增量）

数据：Data/awlt/jsonl/train_mmmu_test.jsonl（MMMU test split）
评测：训练完用 eval_vllm.py（生成式）与 eval_baseline.py --prompt fig_letter（logits）各跑一次

用法：
  python train_lora.py --mode sft --output /ssd/yanjc/models/ckpt_e1_lora
  python train_lora.py --mode pplt --k 4 --output /ssd/yanjc/models/ckpt_e2_k4
"""
import argparse, json, math, os, random, time
from dataclasses import dataclass

import torch.distributed as dist

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset
from transformers import AutoProcessor, AutoConfig, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model

ROOT = os.environ.get("AWT_ROOT", "/ssd/yanjc")
OUT = f"{ROOT}/Data/awlt"
LETTERS = [chr(ord("A") + i) for i in range(24)]


def build_body(rec, mode, k=0):
    opts = "\n".join(f"({o['label']}) {o['text']}" for o in rec["options"])
    body = f"Question: {rec['question']}\nOption:\n{opts}"
    # 明确要求直接给字母；Answer: 由调用方拼在 chat template 之后
    body += "\nReply with the option's letter only, no explanation."
    return body


class MCQDataset(Dataset):
    def __init__(self, path, mode, k, limit=None, preload=False, max_img_tokens=512, rank=0, world=1):
        self.rows = [json.loads(l) for l in open(path)]
        if limit:
            self.rows = self.rows[:limit]
        self.mode, self.k = mode, k
        self.imgs = {}
        if preload:
            # 只在本 rank 负责的样本上预解码，省内存
            budget = max_img_tokens * 28 * 28
            idx = list(range(len(self.rows)))[rank::world]
            t0 = time.time()
            for n, i in enumerate(idx):
                r = self.rows[i]
                if not r.get("image"):
                    continue
                try:
                    im = Image.open(os.path.join(OUT, r["image"])).convert("RGB")
                    w, h = im.size
                    if w * h > budget:
                        sc = (budget / (w * h)) ** 0.5
                        im = im.resize((max(28, int(w * sc)), max(28, int(h * sc))), Image.BILINEAR)
                    self.imgs[i] = im
                except Exception:
                    pass
                if (n + 1) % 500 == 0:
                    print(f"  [preload rank{rank}] {n+1}/{len(idx)} {time.time()-t0:.0f}s", flush=True)
            print(f"[preload rank{rank}] {len(self.imgs)} 张图，{time.time()-t0:.0f}s", flush=True)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return i


def letter_ids(tok):
    """返回 {字母: 目标 token id} 与 {字母: [所有单 token 形式]}。

    实测：在 "Answer:" 之后模型几乎不给裸字母概率（p≈0），
    但会给带前导空格的形式一点概率，因此训练目标取带空格那一个。
    """
    ids, all_forms = {}, {}
    for L in LETTERS:
        forms = []
        for cand in (" " + L, L):
            got = tok.encode(cand, add_special_tokens=False)
            if len(got) == 1 and got[0] not in forms:
                forms.append(got[0])
        all_forms[L] = forms
        if forms:
            ids[L] = forms[0]        # 优先带空格形式
    return ids, all_forms


def collate(batch, proc, lid, mode, k, max_img_tokens, img_cache=None):
    texts, images, targets = [], [], []
    for idx, rec in batch:
        img = None
        if rec["image"]:
            if img_cache is not None and idx in img_cache:
                img = img_cache[idx]
            else:
                try:
                    img = Image.open(os.path.join(OUT, rec["image"])).convert("RGB")
                except Exception:
                    img = None
        content = []
        if img is not None:
            content.append({"type": "image"})
        content.append({"type": "text", "text": build_body(rec, mode, k)})
        msgs = [{"role": "user", "content": content}]
        prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        # 与评测完全一致：Answer: 拼在 assistant 轮内部
        prompt += "Answer:" if mode != "pplt" else "Answer:\n" + ("\u2028" * k)
        texts.append(prompt)
        images.append(img)
        targets.append(lid.get(rec["answer"]))

    inp = proc(text=texts, images=[i for i in images if i is not None] or None,
               return_tensors="pt", padding=True, max_pixels=max_img_tokens * 28 * 28)
    labels = torch.full((len(batch),), -100, dtype=torch.long)
    for j, t in enumerate(targets):
        labels[j] = t if t is not None else -100
    return inp, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=f"{ROOT}/models/Qwen3-VL-2B-Instruct")
    ap.add_argument("--data", default=f"{OUT}/jsonl/train_mmmu_test.jsonl")
    ap.add_argument("--mode", default="sft", choices=["sft", "pplt"])
    ap.add_argument("--k", type=int, default=0, help="PPLT 的 slot 数")
    ap.add_argument("--output", required=True)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--max-img-tokens", type=int, default=512)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--preload", action="store_true", default=True, help="图片预解码进内存")
    ap.add_argument("--no-preload", dest="preload", action="store_false")
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--wandb-project", default="jev-latent-loop")
    ap.add_argument("--wandb-name", default=None)
    ap.add_argument("--wandb-mode", default="online", choices=["online", "offline", "disabled"])
    args = ap.parse_args()

    torch.manual_seed(0); random.seed(0)

    # DDP（torchrun 启动时生效）；单卡时 rank=0 走普通路径
    ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if ddp:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank(); world = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        torch.cuda.set_device(local_rank)
        dev = torch.device("cuda", local_rank)
    else:
        rank, world, dev = 0, 1, torch.device("cuda", 0)

    def log(*a):
        if rank == 0:
            print(*a, flush=True)

    log(f"[setup] mode={args.mode} k={args.k} 输出={args.output} world={world}")

    # ---- wandb（只在 rank0 记录）----
    wb = None
    if rank == 0 and not args.no_wandb:
        try:
            import wandb
            wb = wandb.init(project=args.wandb_project,
                            name=args.wandb_name or os.path.basename(args.output),
                            mode=args.wandb_mode, config=vars(args))
            log(f"[wandb] mode={args.wandb_mode} project={args.wandb_project} url={getattr(wb,'url','')}")
        except Exception as e:
            log(f"[wandb] 初始化失败，继续只写日志文件：{type(e).__name__}: {e}")

    cfg = AutoConfig.from_pretrained(args.model, local_files_only=True)
    mt = getattr(cfg, "model_type", "")
    proc = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    tok = proc.tokenizer
    tok.padding_side = "left"

    # PPLT：新增 <slot> token
    if args.mode == "pplt" and args.k > 0:
        tok.add_special_tokens({"additional_special_tokens": ["<slot>"]})
        SLOT_ID = tok.convert_tokens_to_ids("<slot>")
        print(f"[setup] <slot> id = {SLOT_ID}", flush=True)
    else:
        SLOT_ID = None

    if mt.startswith("qwen3_vl"):
        from transformers import Qwen3VLForConditionalGeneration as M
    else:
        from transformers import Qwen2_5_VLForConditionalGeneration as M
    model = M.from_pretrained(args.model, dtype=torch.bfloat16,
                              device_map={"": local_rank} if ddp else {"": 0},
                              attn_implementation="sdpa", local_files_only=True)
    if args.mode == "pplt":
        model.resize_token_embeddings(len(tok))

    lora = LoraConfig(r=args.lora_r, lora_alpha=args.lora_r * 2, lora_dropout=0.05,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"],
                      bias="none", task_type="CAUSAL_LM",
                      modules_to_save=["embed_tokens", "lm_head"] if args.mode == "pplt" else None)
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    model.gradient_checkpointing_enable()
    # 梯度检查点 + 冻结底座时，输入 embed 不参与反向 -> 必须显式打开，否则 loss 无 grad_fn
    model.enable_input_require_grads()
    if ddp:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank], output_device=local_rank,
            find_unused_parameters=False)
    model.train()

    lid, lid_forms = letter_ids(tok)
    print(f"[setup] 字母 id: {len(lid)} 个（用带空格形式 {lid['A']} 等）", flush=True)

    ds = MCQDataset(args.data, args.mode, args.k, args.limit,
                    preload=args.preload, max_img_tokens=args.max_img_tokens,
                    rank=rank, world=world)
    per_rank = math.ceil(len(ds) / world)
    steps_per_epoch = math.ceil(per_rank / args.batch_size / args.grad_accum)
    total_steps = int(steps_per_epoch * args.epochs)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    sched = get_cosine_schedule_with_warmup(opt, int(total_steps * 0.05), total_steps)
    log(f"[setup] 样本 {len(ds)}（每卡 {per_rank}），总步数 {total_steps}")

    # U+2028 -> <slot>
    U2028 = "\u2028"
    def to_slot_ids(ids):
        return torch.where(ids == tok.convert_tokens_to_ids(U2028) if U2028 in tok.get_vocab() else
                           torch.zeros_like(ids, dtype=torch.bool), torch.full_like(ids, SLOT_ID), ids) \
               if SLOT_ID is not None else ids

    os.makedirs(args.output, exist_ok=True)
    step, mb, t0, run_loss, n_ok = 0, 0, time.time(), 0.0, 0
    for ep in range(int(math.ceil(args.epochs))):
        idx = list(range(len(ds))); random.shuffle(idx)
        if ddp:
            idx = idx[rank::world]
        for b in range(0, len(idx), args.batch_size * args.grad_accum):
            chunk = [(i, ds.rows[i]) for i in idx[b: b + args.batch_size * args.grad_accum]]
            opt.zero_grad(set_to_none=True)
            for j in range(0, len(chunk), args.batch_size):
                mini = chunk[j: j + args.batch_size]
                _t0 = time.time()
                inp, labels = collate(mini, proc, lid, args.mode, args.k, args.max_img_tokens,
                                      img_cache=ds.imgs if args.preload else None)
                _t1 = time.time()
                if SLOT_ID is not None:
                    inp["input_ids"] = to_slot_ids(inp["input_ids"])
                inp = {k: v.to(dev) if torch.is_tensor(v) else v for k, v in inp.items()}
                logits = model(**inp).logits[:, -1, :]          # 最后一个位置（Answer: 后）
                loss = F.cross_entropy(logits.float(), labels.to(dev), ignore_index=-100)
                _t2 = time.time()
                (loss / args.grad_accum).backward()
                if step < 3 and rank == 0:
                    print(f"  [time] collate={(_t1-_t0)*1000:.0f}ms fwd={(_t2-_t1)*1000:.0f}ms bwd={(time.time()-_t2)*1000:.0f}ms", flush=True)
                run_loss += loss.item(); n_ok += int((labels != -100).sum()); mb += 1
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step(); sched.step(); step += 1
            if step % args.log_every == 0:
                el = time.time() - t0
                avg_loss = run_loss / args.log_every
                log(f"[{step}/{total_steps}] loss={avg_loss:.4f} "
                    f"lr={sched.get_last_lr()[0]:.2e} {el:.0f}s")
                if wb is not None:
                    wb.log({"train/loss": avg_loss, "train/lr": sched.get_last_lr()[0],
                            "train/step": step, "train/elapsed_s": el})
                run_loss = 0.0
            if step % args.save_every == 0:
                if rank == 0:
                    (model.module if ddp else model).save_pretrained(args.output)
                    tok.save_pretrained(args.output)
                    log(f"  saved -> {args.output}")
                    if wb is not None:
                        wb.log({"train/checkpoint": step})
    if rank == 0:
        (model.module if ddp else model).save_pretrained(args.output)
        tok.save_pretrained(args.output)
        log(f"[done] {args.output}  用时 {(time.time()-t0)/60:.1f} 分钟")
        if wb is not None:
            wb.finish()
    if ddp:
        dist.barrier(); dist.destroy_process_group()


if __name__ == "__main__":
    main()
