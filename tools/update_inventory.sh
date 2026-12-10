#!/usr/bin/env bash
# 刷新 CLAUDE.md 里的 /ssd/yanjc 清单段。只读 /ssd，只改标记块内。
set -euo pipefail
PY="${AWT_ROOT:-/ssd/yanjc}/anaconda3/envs/awlt/bin/python"
exec "$PY" "$(dirname "$0")/update_inventory.py"
