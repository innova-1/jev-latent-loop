#!/usr/bin/env bash
# fetch_data.sh —— 从 hf-mirror 拉数据集（不依赖 huggingface_hub）
# 用法：bash fetch_data.sh [repo ...]     默认拉 6 个
# 特性：API 列文件 → curl 断点续传 → 逐文件日志 → 失败重试 3 次
set -uo pipefail

ROOT="${AWT_ROOT:-/ssd/yanjc}"
DEST="$ROOT/Data/awlt/raw"
LOG="$ROOT/log/awlt/fetch"
mkdir -p "$DEST" "$LOG"

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export http_proxy="${http_proxy:-http://10.0.0.204:1080}"
export https_proxy="${https_proxy:-http://10.0.0.204:1080}"

REPOS=("${@:-}")
if [[ -z "${REPOS[0]:-}" ]]; then
  REPOS=(cais/mmlu lmms-lab/ChartQA lmms-lab/ai2d derek-thomas/ScienceQA lmms-lab/MMMU osunlp/Mind2Web)
fi

dl() {  # $1=url  $2=outfile
  local url="$1" out="$2" i
  mkdir -p "$(dirname "$out")"
  for i in 1 2 3; do
    if curl -sSL --retry 2 --retry-delay 3 -C - -o "$out" --max-time 3600 "$url"; then
      return 0
    fi
    echo "  retry $i: $url" >&2; sleep 5
  done
  echo "  FAILED: $url" >&2; return 1
}

for repo in "${REPOS[@]}"; do
  name="${repo##*/}"
  out="$DEST/$name"
  echo "=== $repo -> $out"
  json=$(curl -sSL -m 60 "$HF_ENDPOINT/api/datasets/$repo/tree/main?recursive=true") || { echo "  api failed"; continue; }
  mapfile -t files < <(printf '%s' "$json" | python3 -c '
import sys, json
d = json.load(sys.stdin)
for x in d:
    if x.get("type") == "file":
        print(x["path"])
')
  echo "  ${#files[@]} files"
  n=0
  for f in "${files[@]}"; do
    enc=$(python3 -c 'import sys,urllib.parse;print(urllib.parse.quote(sys.argv[1]))' "$f")
    dl "https://hf-mirror.com/datasets/$repo/resolve/main/$enc" "$out/$f"
    n=$((n+1))
    (( n % 20 == 0 )) && echo "  [$n/${#files[@]}] $(du -sh "$out" 2>/dev/null | cut -f1)"
  done
  echo "  done: $(du -sh "$out" 2>/dev/null | cut -f1)"
done

echo "=== 汇总"
du -sh "$DEST"/* 2>/dev/null
df -h "$ROOT" | tail -1
