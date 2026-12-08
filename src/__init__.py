"""IAD_decision_agent — SMFA（语义调制融合适配器）两阶段原型。

对外入口见 src.cli：
    finetune  LoRA SFT LLaVA-1.6/OneVision 7B on CoT-M
    extract   离线抽取 VLM 调制 (h, Z) 并缓存
    stage1    稠密监督蒸馏（解码器 + 恒等/VLM 调制）
    stage2    GRPO 策略微调（冻结解码器，优化不可微指标）
    eval      评测 + 闸门（SQ0/SQ2/SQ4）
"""

__version__ = "0.2.0"
