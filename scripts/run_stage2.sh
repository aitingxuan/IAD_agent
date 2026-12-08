#!/usr/bin/env bash
# 3) Stage2 GRPO 策略微调（冻结解码器，只读缓存，< 6GB）
set -euo pipefail
cd "$(dirname "$0")/.."
python -m src.cli stage2 --config config.yaml "$@"
