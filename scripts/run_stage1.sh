#!/usr/bin/env bash
# 2) Stage1 稠密蒸馏（不加载 7B，< 6GB）
#   stage1.use_vlm=false -> 纯 M1 底座；true -> 接 VLM 调制(M2)
set -euo pipefail
cd "$(dirname "$0")/.."
python -m src.cli stage1 --config config.yaml "$@"
