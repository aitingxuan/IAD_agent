#!/usr/bin/env bash
# 主流程（跨域，VLM 入环）：Stage1 → target 评测 → Stage2 → 再评测
# 评测 Stage2 前，请把 config.eval.stage2_weights 指向 stage2.out
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== [1/3] Stage1 端到端 (source 训练, target 零样本评测) =="
python -m src.cli stage1 --config config.yaml "$@"

echo "== [2/3] Stage2 GRPO (继续训 LoRA + 策略头) =="
python -m src.cli stage2 --config config.yaml "$@"

echo "== [3/3] 评测 (Stage2)：先设 eval.stage2_weights=stage2.pt) =="
python -m src.cli eval   --config config.yaml "$@"
