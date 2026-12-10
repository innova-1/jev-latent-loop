#!/usr/bin/env bash
# 多卡并行生成 MMMU 答案：每题独立，按全局序号轮转分片，跑完自动合并。
#
# 用法：
#   bash eval/launch_generate.sh 0,1,2,3 --model Qwen3-VL-2B-Instruct \
#        --mode direct --max-new-tokens 2048 \
#        --out /ssd/yanjc/results/mmmu_official/qwen3vl2b-val-direct
#
# 说明：
#   · 第一个参数是 GPU 列表，逗号分隔；分片数 = GPU 数，每进程只用自己那张卡。
#   · 每进程日志写到 /ssd/yanjc/log/awlt/gen_shard<i>.log（可用 LOG 覆盖）。
#   · 全部进程结束后自动执行 --merge，把 output.shardN.json 合成 output.json。
#   · 某张卡已跑完、另一张还在跑时，不会重复计算：分片是静态切分的，重跑会整片重算。
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "用法: bash eval/launch_generate.sh <gpu列表,如 0,1,2,3> [gen_mmmu_official.py 的参数...]" >&2
  exit 1
fi

GPUS="$1"; shift
IFS=',' read -ra GPU_ARR <<< "$GPUS"
N=${#GPU_ARR[@]}

PY=${PY:-/ssd/yanjc/anaconda3/envs/awlt/bin/python}
LOG=${LOG:-/ssd/yanjc/log/awlt}
mkdir -p "$LOG"

echo "分片数 $N，GPU: $GPUS"
pids=()
for i in "${!GPU_ARR[@]}"; do
  echo "  分片 $i -> GPU ${GPU_ARR[$i]}  (日志 $LOG/gen_shard$i.log)"
  CUDA_VISIBLE_DEVICES="${GPU_ARR[$i]}" \
  HF_HOME=${HF_HOME:-/ssd/yanjc/hf_cache} \
  TMPDIR=${TMPDIR:-/ssd/yanjc/tmp} \
    "$PY" -I "$(dirname "$0")/gen_mmmu_official.py" \
      --shards "$N" --shard "$i" --device cuda:0 "$@" \
      > "$LOG/gen_shard$i.log" 2>&1 &
  pids+=($!)
done

fail=0
for p in "${pids[@]}"; do
  if ! wait "$p"; then fail=1; fi
done
if [ "$fail" -ne 0 ]; then
  echo "有分片失败，日志见 $LOG/gen_shard*.log；仍尝试合并已完成部分" >&2
fi

"$PY" -I "$(dirname "$0")/gen_mmmu_official.py" --merge "$@"
echo "完成：$*"
