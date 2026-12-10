#!/usr/bin/env bash
# run_c_pipeline.sh —— C 方案：等下载 → 修补 0 字节分片 → 转 TextVQA/DocVQA → 追加进训练集
# 设计：全程后台，不做任何破坏性写；失败只影响新增，不影响已有 train.jsonl
set -u
LOG=/ssd/yanjc/log/awlt/c_pipeline.log
RAW=/ssd/yanjc/Data/awlt/raw
export http_proxy=http://10.0.0.204:1080 https_proxy=http://10.0.0.204:1080

log() { echo "[$(date +%H:%M:%S)] $*" >> "$LOG"; }

log "=== C pipeline start ==="

# 1) 等主下载结束
while ! grep -q ALL_DONE /ssd/yanjc/log/awlt/tvqa_docvqa.log 2>/dev/null; do
  sleep 120
done
log "main download done"

# 2) 修补：把所有 0 字节分片逐条重下（-C - 续传）
cd "$RAW" || exit 1
for pair in "TextVQA:lmms-lab/TextVQA:TextVQA" "DocVQA:lmms-lab/DocVQA:DocVQA"; do
  dir="${pair%%:*}"; rest="${pair#*:}"; repo="${rest%%:*}"
  lst="/tmp/${dir}.list"
  [ -s "$lst" ] || { log "跳过 $dir：无文件清单"; continue; }
  n=0
  while read -r f; do
    out="$dir/$f"
    if [ ! -s "$out" ]; then
      mkdir -p "$(dirname "$out")"
      log "  repair $dir/$f"
      curl -sSL --retry 3 -C - -o "$out" "https://hf-mirror.com/datasets/$repo/resolve/main/$f" && n=$((n+1))
    fi
  done < "$lst"
  left=$(find "$dir" -name '*.parquet' -size 0 2>/dev/null | wc -l)
  log "  $dir: 修补 $n 个，仍为 0 字节 $left 个"
done

# 3) 转换（只追加训练集，带备份+原子替换）
cd /home/yanjc/jev-latent-loop || exit 1
log "开始转换"
/ssd/yanjc/anaconda3/envs/awlt/bin/python -u scripts/build_extra.py --limit-per-set 6000 >> "$LOG" 2>&1
log "=== C pipeline end ==="
