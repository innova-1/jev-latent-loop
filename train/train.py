#!/usr/bin/env python
"""train.py -- 阶段 2 经典 JEV 式 LoRA SFT（答案位置对选项字母做 CE）。

定义（stage2-jev-baseline.md）：单次前向；在最后位置（Answer: 之后）只对本题选项字母的 logits 做 CE；
LoRA r=16（q/k/v/o + gate/up/down）；不生成、不引控制 token。

特性：
  - 配置驱动：python train/train.py --config configs/e1-q25vl3b-sft-s0.yaml
  - 可续跑：保存 {adapter, optimizer, scheduler, step, rng}，--resume 从 last 继续，轨迹确定
  - 排除表：configs/exclusions.json 的 train_exclude 只在内存里过滤，不改 jsonl
  - 选项置换增强、dev 监控：默认关（未获用户确认），由配置开关控制
  - 不用 MMMU validation 选 checkpoint；最终 checkpoint 固定为最后一步
  - 不预解码图片（T0 实测：缓存 8.3ms vs 读盘 8.3ms）

单卡:  CUDA_VISIBLE_DEVICES=7 python train/train.py --config CFG [--limit 64] [--max-steps 20]
多卡:  torchrun --nproc_per_node=N train/train.py --config CFG
"""
import argparse
import contextlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.distributed as dist
import torch.nn.functional as F

from jev import data, paths, tracking
from jev.models import loader

EXCLUSIONS = paths.REPO / "configs" / "exclusions.json"


def load_cfg(p):
    import yaml
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--limit", type=int, default=0, help="只取前 N 条（冒烟）")
    ap.add_argument("--max-steps", type=int, default=0, help="提前停（冒烟）；调度器仍按完整步数")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--wandb-mode", default=None, choices=["online", "offline", "disabled"])
    args = ap.parse_args()
    cfg = load_cfg(args.config)

    ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if ddp:
        dist.init_process_group(backend="nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        local = int(os.environ.get("LOCAL_RANK", rank))
    else:
        rank, world, local = 0, 1, 0
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)

    def log(*a):
        if rank == 0:
            print(*a, flush=True)

    run_id = cfg["run_id"]
    seed = int(cfg.get("seed", 0))
    torch.manual_seed(seed)
    random.seed(seed)
    out_dir = paths.ckpt_dir(run_id)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- 数据 ----
    rows = data.load_jsonl(cfg.get("train_data", str(paths.TRAIN_MMMU_TEST)))
    ex = set()
    if EXCLUSIONS.exists():
        ex = set(json.loads(EXCLUSIONS.read_text()).get("train_exclude", {}).get(
            Path(cfg.get("train_data", str(paths.TRAIN_MMMU_TEST))).name, []))
    n0 = len(rows)
    rows = [r for r in rows if r["id"] not in ex]
    n_ex = n0 - len(rows)
    if args.limit:
        rows = rows[: args.limit]
    log(f"[data] {n0} 条，排除 {n_ex} 条（排除表 {len(ex)} 个 id），使用 {len(rows)} 条")

    # ---- 模型 ----
    mpath = paths.model_path(cfg["model"])
    proc = loader.load_processor(mpath)
    target, _ = data.letter_ids(proc.tokenizer)
    M = loader.model_class(mpath)
    model = M.from_pretrained(mpath, dtype=torch.bfloat16, device_map={"": local},
                              attn_implementation=cfg.get("attn", "sdpa"), local_files_only=True)
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    r = int(cfg.get("lora_r", 16))
    model = get_peft_model(model, LoraConfig(
        r=r, lora_alpha=2 * r, lora_dropout=float(cfg.get("lora_dropout", 0.05)), bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.train()
    if rank == 0:
        model.print_trainable_parameters()
    core = model
    if ddp:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local], output_device=local,
                                                          find_unused_parameters=False)
    params = [p for p in core.parameters() if p.requires_grad]

    # ---- 步数与调度 ----
    bs, accum = int(cfg.get("batch_size", 1)), int(cfg.get("grad_accum", 8))
    epochs = float(cfg.get("epochs", 2))
    per_step = bs * accum * world                      # 每个优化步消耗的样本数（全局）
    spe = max(1, len(rows) // per_step)                # 每 epoch 的优化步数（丢尾）
    total = max(1, int(spe * epochs))
    opt = torch.optim.AdamW(params, lr=float(cfg.get("lr", 1e-4)), weight_decay=float(cfg.get("weight_decay", 0.0)))
    from transformers import get_cosine_schedule_with_warmup
    sched = get_cosine_schedule_with_warmup(opt, int(total * float(cfg.get("warmup", 0.05))), total)
    log(f"[plan] 样本 {len(rows)} world={world} bs={bs} accum={accum} -> 每步 {per_step} 样本，{spe} 步/epoch，总 {total} 步")

    step = 0
    last = out_dir / "last"
    if args.resume and (last / "trainer.pt").exists():
        st = torch.load(last / "trainer.pt", map_location="cpu", weights_only=False)
        set_peft_model_state_dict(core, st["adapter"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        step = st["step"]
        torch.set_rng_state(st["rng_cpu"])
        if "rng_cuda" in st:
            torch.cuda.set_rng_state(st["rng_cuda"])
        log(f"[resume] 从第 {step} 步继续")

    tr = tracking.init_tracker(run_id, cfg.get("group", "s2-jev"), cfg | {"n_train": len(rows), "total_steps": total},
                               tags=["train", Path(cfg["model"]).name], job_type="train",
                               mode=args.wandb_mode, enabled=(rank == 0))

    max_pixels = data.max_pixels_from_tokens(int(cfg.get("max_img_tokens", data.DEFAULT_MAX_IMG_TOKENS)))
    style = cfg.get("prompt_style", "fig_letter")
    shuf = bool(cfg.get("option_shuffle", False))

    def save(tag):
        if rank != 0:
            return
        d = out_dir / tag
        tmp = out_dir / (tag + ".tmp")
        tmp.mkdir(parents=True, exist_ok=True)
        core.save_pretrained(str(tmp))
        torch.save({"adapter": get_peft_model_state_dict(core), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "step": step, "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state()}, tmp / "trainer.pt")
        if d.exists():
            import shutil
            shutil.rmtree(d)
        tmp.rename(d)

    def batch_order(ep):
        idx = list(range(len(rows)))
        random.Random(seed * 1000 + ep).shuffle(idx)
        idx = idx[: spe * per_step]
        return idx[rank::world]                        # 本 rank 的样本序列

    t0, run_loss, run_n, run_ok = time.time(), 0.0, 0, 0
    stop_at = args.max_steps or total
    while step < min(total, stop_at):
        ep, within = divmod(step, spe)
        mine = batch_order(ep)
        base = within * bs * accum
        chunk = mine[base: base + bs * accum]
        opt.zero_grad(set_to_none=True)
        for j in range(0, len(chunk), bs):
            recs = [rows[i] for i in chunk[j: j + bs]]
            if shuf:
                recs = [data.shuffle_options(rc, seed * 1000 + ep) for rc in recs]  # 由 (seed, epoch) 决定，续跑可复现
            inp, _ = data.collate(proc, recs, style, max_pixels, "real")
            inp = {k: v.to(dev) if torch.is_tensor(v) else v for k, v in inp.items()}
            last_mb = (j + bs) >= len(chunk)
            ctx = model.no_sync() if (ddp and not last_mb) else contextlib.nullcontext()
            with ctx:
                try:
                    logits = model(**inp, logits_to_keep=1).logits[:, -1, :]
                except TypeError:
                    logits = model(**inp).logits[:, -1, :]
                loss = 0.0
                for b, rc in enumerate(recs):
                    ids = [target[o["label"]] for o in rc["options"] if o["label"] in target]
                    gi = [o["label"] for o in rc["options"] if o["label"] in target].index(rc["answer"])
                    lg = logits[b, torch.tensor(ids, device=dev)].float()[None]
                    loss = loss + F.cross_entropy(lg, torch.tensor([gi], device=dev))
                    run_ok += int(lg.argmax(-1).item() == gi)
                loss = loss / len(recs)
                (loss / accum).backward()
            run_loss += float(loss.item())
            run_n += 1
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        step += 1
        if step % int(cfg.get("log_every", 5)) == 0 or step == total:
            el = time.time() - t0
            msg = {"train/loss": run_loss / run_n, "train/acc": run_ok / (run_n * bs), "train/lr": sched.get_last_lr()[0],
                   "train/grad_norm": float(gn), "train/step": step,
                   "train/s_per_step": el / int(cfg.get("log_every", 5)),
                   "train/mem_gib": torch.cuda.max_memory_allocated() / 2 ** 30}
            log(f"[{step}/{total}] loss={msg['train/loss']:.4f} acc={msg['train/acc']:.3f} lr={msg['train/lr']:.2e} "
                f"gn={msg['train/grad_norm']:.2f} mem={msg['train/mem_gib']:.1f}GiB {el:.0f}s")
            tr.log(msg, step=step)
            run_loss, run_n, run_ok, t0 = 0.0, 0, 0, time.time()
        if step % int(cfg.get("save_every", 200)) == 0:
            save("last")

    save("last")
    if step >= total:
        save("final")
        log(f"[done] {out_dir / 'final'}")
    else:
        log(f"[stop] 提前停在第 {step}/{total} 步（--max-steps），未写 final")
    tr.finish()
    if ddp:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
