#!/usr/bin/env python
"""run_eval.py —— evalkit 的统一评测入口。

全部行为由配置文件决定，命令行只做覆盖与查看：

  python eval/run_eval.py --list                      列出每一步可用的适配器
  python eval/run_eval.py -c configs/eval/b2_logits.yaml --show-prompt 0
                                                      打印第 1 题题面的完整构成
  python eval/run_eval.py -c ... --dry-run            只准备数据与题面，不载模型
  python eval/run_eval.py -c ... --limit 32 -o reading.batch_size=4
                                                      覆写任意配置项（section.field）
  python eval/run_eval.py -c ...                      完整评测并写结果

CUDA_VISIBLE_DEVICES=6 python eval/run_eval.py -c configs/eval/b2_logits.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jev.evalkit import EvalConfig, Runner, available, evaluate


def _parse_overrides(pairs: list[str]) -> dict:
    """-o key=value；value 按 JSON 解析，失败则当字符串。key 用 section.field。"""
    out = {}
    for item in pairs:
        key, _, value = item.partition("=")
        try:
            out[key.strip()] = json.loads(value)
        except json.JSONDecodeError:
            out[key.strip()] = value
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", default=None, help="YAML 配置文件")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("-o", "--override", nargs="*", default=[], metavar="section.field=value")
    ap.add_argument("--show-prompt", type=int, default=None, metavar="INDEX",
                    help="打印第 INDEX 题的题面构成后退出")
    ap.add_argument("--dry-run", action="store_true", help="只准备数据与题面，不载模型、不评测")
    ap.add_argument("--list", action="store_true", help="列出每一步可用的适配器")
    args = ap.parse_args()

    if args.list:
        for step, names in available().items():
            print(f"{step:9s} {names}")
        return 0

    if not args.config:
        ap.error("需要 -c/--config（或用 --list 查看适配器）")

    cfg = EvalConfig.load(args.config).merge(
        run_id=args.run_id,
        **{k: v for k, v in {"dataset.limit": args.limit}.items() if v is not None},
        **_parse_overrides(args.override),
    )

    if args.show_prompt is not None:
        print(Runner(cfg).describe_prompt(args.show_prompt))
        return 0

    if args.dry_run:
        runner = Runner(cfg)
        runner.build_prompts()
        print(f"[dry-run] {len(runner.samples)} 条样本；题面不发送给模型。"
              f"\n{runner.describe_prompt(0)}")
        return 0

    summary = evaluate(cfg)
    print(json.dumps({k: v for k, v in summary.items() if k != "by_subject"},
                     ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
