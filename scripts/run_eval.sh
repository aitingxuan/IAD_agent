#!/usr/bin/env bash
# 4) 评测 + 闸门(SQ0/SQ2/SQ4)
set -euo pipefail
cd "$(dirname "$0")/.."
python -m src.cli eval --config config.yaml "$@"
