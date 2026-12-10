#!/usr/bin/env bash
# setup_server.sh —— 在 /ssd/yanjc 下建与 shiyh / lihx 一致的目录规范
#
# 用法（在目标机器的登录 shell 里，不要在 agent shell 里跑）：
#   bash setup_server.sh            # 建目录 + 写 .bashrc 片段 + 自检
#   bash setup_server.sh --dry-run  # 只看会做什么
#
# 设计约束（来自集群文档）：
#   * /home 配额小且单机不互通 -> 一切可复用资产放 /ssd
#   * /ssd 不能 git clone      -> 只在 /home 克隆，再 cp 过来
#   * 代理 10.0.0.204:1080 是唯一出口，且 1 Mbps
#   * 缓存类目录（pip/tmp/hf）必须重定向，否则会写满 /home

set -euo pipefail

ROOT="${ROOT:-/ssd/yanjc}"
DRY=0
[[ "${1:-}" == "--dry-run" ]] && DRY=1

say()  { printf '\033[36m[setup]\033[0m %s\n' "$*"; }
warn() { printf '\033[33m[warn ]\033[0m %s\n' "$*"; }
die()  { printf '\033[31m[fail ]\033[0m %s\n' "$*" >&2; exit 1; }

run() {
  if (( DRY )); then echo "  + $*"; else "$@"; fi
}

# ---------- 0. 前置检查 ----------
say "root = $ROOT"
[[ -d /ssd ]] || die "/ssd 不存在"
# 注意：要测的是 $ROOT 可写，不是 /ssd 根目录（根目录通常属 root）
if [[ ! -d "$ROOT" ]]; then
  if (( DRY )); then echo "  + mkdir -p $ROOT"; else mkdir -p "$ROOT" || die "无法创建 $ROOT"; fi
fi
if [[ -d "$ROOT" && ! -w "$ROOT" ]]; then
  if (( DRY )); then warn "$ROOT 不可写（dry-run 继续，仅预览）"
  else die "$ROOT 不可写"; fi
fi
if [[ ! -d "$ROOT" ]]; then
  warn "$ROOT 不存在，尝试创建"
  run mkdir -p "$ROOT" || die "无法创建 $ROOT"
fi

HOME_AVAIL=$(df -Pm /home | awk 'NR==2{print $4}')
(( HOME_AVAIL < 2000 )) && warn "/home 仅剩 ${HOME_AVAIL} MB，务必把缓存重定向到 /ssd"

# ---------- 1. 目录骨架 ----------
DIRS=(
  anaconda3        # 与 shiyh / lihx 一致：conda 本体放这
  envs             # 每项目一个 env_*
  models           # 只放符号链接，不复制权重
  project          # 代码
  Data             # 数据集
  log
  results
  Software
  tmp
  pip_cache
  pip_tmp
  hf_cache
)
say "创建 ${#DIRS[@]} 个目录"
for d in "${DIRS[@]}"; do run mkdir -p "$ROOT/$d"; done

# 项目子目录
for d in project/awlt Data/awlt Data/awlt/{raw,images,jsonl} results/awlt log/awlt; do
  run mkdir -p "$ROOT/$d"
done

# ---------- 2. 模型只做软链 ----------
say "为公共权重建软链（不复制，7B 一份就 16.6 GB）"
link_model() {
  local src="/ssd/common/LLMs/$1" dst="$ROOT/models/$1"
  [[ -d "$src" ]] || { warn "缺失 $src，跳过"; return; }
  if [[ -L "$dst" || -e "$dst" ]]; then say "  已存在 $1"; else run ln -s "$src" "$dst"; fi
}
for m in Qwen2.5-VL-3B-Instruct gemma-3-4b-it OpenGVLab-InternVL2_5-1B Qwen3.5-9B Qwen3.8-27B; do
  link_model "$m"
done

# ---------- 3. .bashrc 片段（带标记，可重复执行） ----------
RC="$HOME/.bashrc"
BEGIN="# >>> awlt-env (managed by setup_server.sh) >>>"
END="# <<< awlt-env <<<"
say "写入 $RC（标记块：$BEGIN）"
if (( DRY )); then
  echo "  + 将插入/替换标记块"
else
  touch "$RC"
  # 先删旧块
  if grep -qF "$BEGIN" "$RC"; then
    awk -v b="$BEGIN" -v e="$END" 'index($0,b){skip=1} !skip{print} index($0,e){skip=0}' "$RC" > "$RC.tmp"
    mv "$RC.tmp" "$RC"
  fi
  cat >> "$RC" <<EOF
$BEGIN
# --- 集群出口：唯一可用代理，1 Mbps ---
export http_proxy=http://10.0.0.204:1080
export https_proxy=http://10.0.0.204:1080
export no_proxy=localhost,127.0.0.1,::1
alias proxy_on="export http_proxy=http://10.0.0.204:1080; export https_proxy=http://10.0.0.204:1080"
alias proxy_off="unset http_proxy; unset https_proxy"

# --- 缓存全部重定向，避免写满 /home ---
export HF_HOME=$ROOT/hf_cache
export HUGGINGFACE_HUB_CACHE=$ROOT/hf_cache/hub
export TRANSFORMERS_CACHE=$ROOT/hf_cache/transformers
export HF_ENDPOINT=https://hf-mirror.com
export PIP_CACHE_DIR=$ROOT/pip_cache
export TMPDIR=$ROOT/tmp
export XDG_CACHE_HOME=$ROOT/tmp/xdg

# --- conda / env ---
export CONDA_PKGS_DIRS=$ROOT/anaconda3/pkgs
export AWT_ROOT=$ROOT

# --- 快捷跳转 ---
alias cdawlt="cd $ROOT/project/awlt"
alias cddata="cd $ROOT/Data/awlt"
alias cdruns="cd $ROOT/log/awlt"
$END
EOF
fi

# ---------- 4. 自检 ----------
say "自检"
{
  echo "root            : $ROOT"
  echo "ssd 可写        : yes"
  echo "/home 余量      : ${HOME_AVAIL} MB"
  echo "anaconda3       : $([[ -d $ROOT/anaconda3/bin ]] && echo yes || echo 'no（待装）')"
  echo "models 软链     : $(find "$ROOT/models" -maxdepth 1 -type l 2>/dev/null | wc -l) 个"
  echo "hf_cache        : $ROOT/hf_cache"
  echo "GPU             : $(command -v nvidia-smi >/dev/null && nvidia-smi -L 2>/dev/null | wc -l || echo 'n/a（容器内不可见）')"
  echo "python          : $(command -v python3 >/dev/null && python3 -V 2>&1 || echo 'n/a')"
} | sed 's/^/  /'

cat <<'NEXT'

下一步（按顺序）：
  1) 重开一个 shell 或 source ~/.bashrc
  2) conda 装到 /ssd：
       wget -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/miniconda/Miniconda3-latest-Linux-x86_64.sh
       bash Miniconda3-latest-Linux-x86_64.sh -b -p /ssd/yanjc/anaconda3
       /ssd/yanjc/anaconda3/bin/conda init bash
  3) 建环境：conda create -n awlt python=3.11 -y && conda activate awlt
  4) 配 pip 清华源，装 torch/transformers/peft（走代理）
  5) 跑 ./check_env.sh 做带宽与 GPU 探针
NEXT
