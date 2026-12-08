"""统一命令行入口（跨域版）。

    python -m src.cli finetune --config config.yaml   # 可选：CoT-M 文本 SFT warm-start
    python -m src.cli extract  --config config.yaml   # 仅 cached 消融：抽取冻结 (h,Z)
    python -m src.cli stage1   --config config.yaml   # 主方法：source 训练（VLM 入环）
    python -m src.cli stage2   --config config.yaml   # GRPO 继续训 LoRA + 策略头
    python -m src.cli eval     --config config.yaml   # target 零样本评测 + 闸门
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_config


def main() -> None:
    ap = argparse.ArgumentParser(description="SMFA 跨域两阶段（VLM 入环，target 零训练）")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("command", choices=["finetune", "extract", "stage1", "stage2", "eval"])
    args = ap.parse_args()

    cfg = load_config(args.config)

    if args.command == "finetune":
        from . import finetune_cotm
        finetune_cotm.run(cfg)
    elif args.command == "extract":
        from . import vlm_engine
        vlm_engine.extract_all(cfg)
    elif args.command == "stage1":
        from . import train_stage1
        train_stage1.run(cfg)
    elif args.command == "stage2":
        from . import train_stage2_grpo
        train_stage2_grpo.run(cfg)
    elif args.command == "eval":
        from . import evaluate
        evaluate.run(cfg)


if __name__ == "__main__":
    main()
