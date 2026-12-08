#!/usr/bin/env bash
# 1) 抽取并缓存 VLM 调制 (h, Z)（冻结 7B 前向，约 14-16GB fp16 / 8-10GB 4bit）
set -euo pipefail
cd "$(dirname "$0")/.."
python -m src.cli extract --config config.yaml "$@"
