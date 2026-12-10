#!/usr/bin/env bash
# check_env.sh —— 开跑前的 8 项体检：目录、配额、代理、带宽、GPU、依赖、模型、数据
# 用法：bash check_env.sh

set -uo pipefail
ROOT="${AWT_ROOT:-/ssd/yanjc}"
PASS=0; FAIL=0; WARN=0
ok()   { printf '\033[32m✓\033[0m %s\n'  "$*"; PASS=$((PASS+1)); }
bad()  { printf '\033[31m✗\033[0m %s\n'  "$*"; FAIL=$((FAIL+1)); }
warn() { printf '\033[33m!\033[0m %s\n'  "$*"; WARN=$((WARN+1)); }

echo "=== 1. 目录与配额 ==="
for d in project Data log results hf_cache tmp; do
  [[ -d "$ROOT/$d" ]] && ok "$ROOT/$d" || bad "缺 $ROOT/$d（先跑 setup_server.sh）"
done
df -h "$ROOT" | tail -1 | awk '{printf "  /ssd 用量 %s / %s（%s）\n",$3,$2,$5}'
H=$(df -Pm /home | awk 'NR==2{print $4}')
(( H < 2000 )) && warn "/home 只剩 ${H} MB，务必确认 HF_HOME / PIP_CACHE_DIR / TMPDIR 已重定向" || ok "/home 余量 ${H} MB"

echo "=== 2. 代理 ==="
if [[ -n "${http_proxy:-}" ]]; then ok "http_proxy=$http_proxy"; else bad "未设代理（集群无直连）"; fi
code=$(curl -s -o /dev/null -m 8 -w '%{http_code}' https://hf-mirror.com 2>/dev/null || echo 000)
[[ "$code" =~ ^(200|301|302|308)$ ]] && ok "hf-mirror 可达（$code）" || bad "hf-mirror 不可达（$code）"

echo "=== 3. 带宽探针（20 MB，1 Mbps 约需 160 s）==="
SPD=$(curl -s -o /dev/null -m 40 -w '%{speed_download}' \
  https://hf-mirror.com/datasets/lmms-lab/ChartQA/resolve/main/README.md 2>/dev/null || echo 0)
SPD=${SPD%.*}
if (( SPD > 0 )); then
  KB=$((SPD/1024))
  if (( KB >= 80 )); then ok "约 ${KB} KB/s"; else warn "仅 ${KB} KB/s，四件套需 $((1700*1024/SPD/60)) 分钟"; fi
else
  warn "探针文件太小，测不出稳态；用 20 MB 文件复测：curl -o /dev/null -w '%{speed_download}' <大文件URL>"
fi

echo "=== 4. GPU ==="
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
  n=$(nvidia-smi -L | wc -l)
  ok "$n 张卡"
  nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader | sed 's/^/  /'
else
  bad "nvidia-smi 不可用（容器内未透传驱动？换到宿主机 shell 再测）"
fi

echo "=== 5. Python 与关键包 ==="
if command -v python >/dev/null 2>&1; then
  ok "$(python -V 2>&1)"
  python - <<'PY' 2>/dev/null || bad "缺包，见下"
import importlib, sys
missing=[]
for m in ["torch","transformers","peft","accelerate","datasets","PIL"]:
    try: mod=importlib.import_module(m); print(f"  ✓ {m:14}{getattr(mod,'__version__','?')}")
    except Exception: missing.append(m)
if missing:
    print("  ✗ 缺:", ", ".join(missing)); sys.exit(1)
PY
else
  bad "没有 python（conda 装了吗）"
fi

echo "=== 6. 模型软链 ==="
for m in Qwen2.5-VL-3B-Instruct gemma-3-4b-it; do
  [[ -e "$ROOT/models/$m" ]] && ok "$m" || warn "缺 $ROOT/models/$m"
done

echo "=== 7. 数据 ==="
for d in mmlu chartqa ai2d scienceqa; do
  if [[ -d "$ROOT/Data/awlt/raw/$d" ]]; then ok "$d $(du -sh "$ROOT/Data/awlt/raw/$d" 2>/dev/null | cut -f1)"
  else warn "未下载 $d"; fi
done

echo "=== 8. 代码 ==="
[[ -d "$ROOT/project/awlt/.git" ]] && ok "git 仓库在位" || warn "代码未就位（记得在 /home 克隆后 cp 过来，/ssd 不能 git clone）"

echo
echo "结果：$PASS 通过 / $WARN 警告 / $FAIL 失败"
(( FAIL == 0 )) || exit 1
