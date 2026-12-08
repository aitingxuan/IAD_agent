#!/usr/bin/env bash
# 0) LoRA SFT LLaVA-1.6 / OneVision 7B on CoT-M （需要大卡，约 24-32GB bf16 / 14-18GB 4bit）
set -euo pipefail
cd "$(dirname "$0")/.."
python -m src.cli finetune --config config.yaml "$@"
