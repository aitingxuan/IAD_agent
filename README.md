# IAD_decision_agent — SAF（语义仲裁稠密融合：LLM 决策 + 稠密渲染，LoRA 两阶段 SFT + GRPO）

**一句话**：**LLM（LLaVA-1.6 OneVision）是决策者**——它读多专家证据，输出①**调度决策**（`action=FUSE/ROUTE` × `regime=peak/soft` × `anchor=信哪个专家`）与②**语义调制** `(h,Z)`；一个**稠密保峰渲染器**作为"被调度的工具"把这些决策落成逐像素权重场。
训练是 **LoRA 两阶段**：**Stage 1 = SFT**（学到"会决策 + 会出调制 + 会保峰融合"）→ **Stage 2 = GRPO**（用不可微的下游指标做奖励，精调调度决策）。

> 设计总纲见 `docs/SEMANTIC_MODULATED_FUSION_TWO_STAGE.md`（该文档已升级为 SAF / 决策式，取代旧版"VLM 仅调制"）。

## 与旧版的关键变化

1. **决策权上移到 LLM**：旧版 VLM 只出调制、决策在解码器里；现在 `action/regime/anchor` 三个离散头都建在 VLM 隐态 `h` 上 → **LLM 真在做调度决策**。
2. **Stage 1 改成 SFT**：`渲染器稠密蒸馏` + `决策头 oracle CE`（anchor=对 GT 最准的专家，regime=peak，action=FUSE），梯度经 `h` 回传进 LoRA。
3. **Stage 2 GRPO 修正**：旧实现 `ratio=ones → surr=adv`（常数），`logp` 根本没进损失、只剩 KL 在动。现在 `loss = -E[min(ρ·A, clip(ρ)·A)] + β·KL(π‖π_ref)`，`logp = 离散三头 + 连续高斯`，`ρ=exp(logp-logp_old)`，**logp 真正参与梯度**；渲染器冻结作环境，KL 约束到 SFT 参考策略。
4. **LLM 换成 LLaVA-1.6 OneVision**（`config.vlm.model_path`）。
5. 评测会按 LLM 决策渲染（`render_with_code`：ROUTE 直接取单专家；FUSE 走 anchor 先验 + regime 温度）。

## 目录

```
src/
  config.py           配置
  calibration.py      百分位校准（每域自身，无标签）
  data_io.py          source/target 域加载（不交叉）
  metrics.py          pixAUROC/AP、bestIoU/F1、B2/B2b/B3 oracle
  fusion_decoder.py   FusionUNet + FiLM + compose + render_with_code(决策→渲染)
  policy.py           DecisionPolicy：VLM 隐态→(离散决策 action/regime/anchor, 连续调制) + GRPO 采样/联合logp/KL
  losses.py           Stage1 稠密蒸馏损失
  vlm_engine.py       LLaVA 加载 / 入环可训练编码器 / 冻结缓存(消融) / debug_stub
  modulation.py       ModPolicy(连续扰动) + identity/cached/inloop 提供器
  train_stage1.py     Stage 1 SFT：渲染器 + 决策头 + LoRA（source 训练，target 零样本评测）
  train_stage2_grpo.py Stage 2 GRPO：修正后的 logp 损失（解码器冻结）
  evaluate.py         跨域评测 + 闸门(SQ0/SQ2) + 按决策渲染
  finetune_cotm.py    可选：CoT-M 文本 SFT warm-start
  cli.py              finetune/extract/stage1/stage2/eval
```

## 数据要求

- **source 域**（训练）：每类需 `RGB + 像素GT + 专家 dumps`
  ```
  <dumps>/<src_cat>/index.json    # {stem:{"tag","gt","path"}}
  <dumps>/<src_cat>/<expert>.npz  # 键=stem 的原始 map
  ```
- **target 域**（评测）：每类需 `RGB + 专家 dumps`（GT 仅评测时用于算指标）。
- source→target 类别**不能有交集**（脚本会按 `source_categories` 从 target 里剔除）。

## 快速形状校验（目标机 CPU，不加载 7B）

```bash
# debug_stub 用极小随机"VLM"占位，验证整条流水线形状/流程（gpu 不参与）
python -m src.cli stage1 --config config_dryrun.yaml
python -m src.cli stage2 --config config_dryrun.yaml
python -m src.cli eval   --config config_dryrun.yaml
```

## 完整流程（A100 级）

先改 `config.yaml` 的 `paths.*` / `dataset.*` 与 VLM 段：

- `vlm.model_path` 指向你**跑 Triad-main 时用的 LLaVA-NeXT 原生权重目录**（如 `llava-v1.6-ov-7b`）；
- `vlm.loader: "llava_next"`（默认）：用 LLaVA-NeXT 仓库自带的 `load_pretrained_model` 加载 `LlavaQwenForCausalLM`，这是**唯一能正确读入该 checkpoint** 的方式；
- `vlm.llava_repo` 指向 `LLaVA-NeXT` 目录（加入 `sys.path`），也可用环境变量 `LLAVA_NEXT_ROOT`；
- 仅当你有 `llava-hf/*-hf` 格式权重时才设 `vlm.loader: "hf"`（走 HF `AutoModelForVision2Seq`）。

```bash
# 0) 可选：CoT-M 文本 SFT warm-start（不改方法本质，仅初始化更好）
python -m src.cli finetune --config config.yaml

# 1) Stage 1 = SFT：渲染器稠密蒸馏 + 决策头 oracle CE + LoRA（source 训练 → 自动 target 零样本评测）
python -m src.cli stage1   --config config.yaml

# 2) Stage 2 = GRPO：修正后的 logp 损失，精调 LLM 的调度决策（解码器冻结）
python -m src.cli stage2   --config config.yaml

# 3) 评测 Stage2 产物：把 config.eval.stage2_weights 设为 stage2.pt 再跑
python -m src.cli eval     --config config.yaml
```

## 消融（证明"VLM 在决策"）

- `vlm.mode`：`inloop`(主方法) / `cached`(冻结特征) / `identity`(纯 M1，无 VLM、无决策头)。
- **SQ2 归零探针**：评测里自动输出"调制开 vs 关"，差值正才说明调制有用。
- 进一步应补 **SQ3 不可替代性**：规则路由 / 小头路由（同动作集，只能看统计）对比 —— 见设计文档 §5。

## 显存（A100 级，7B）

| 任务 | 设置 | 估计显存 |
|---|---|---|
| Stage1 SFT（inloop） | bf16 LoRA + grad-ckpt，bs1~4 | ~30–40 GB（80 舒适） |
| Stage1 SFT（inloop） | `vlm.load_in_4bit: true` | ~18–24 GB |
| Stage2 GRPO（inloop） | G=4 采样，LoRA 在环 + 冻结渲染器 | ~40–60 GB（可减 G/图尺寸） |
| 解码器/决策头-only（identity / cached 消融） | 不加载 7B | < 6 GB |

## 注意事项

- 7B 在环时 `stage1.batch_size` 1~4 + `grad_accum`；`lora.grad_checkpointing: true`；显存紧开 `vlm.load_in_4bit`。
- **Stage2 调参**：`stage2.temperature` 控制探索、`kl_beta` 控制到 SFT 参考策略的漂移、`group_size` 控制方差。扰动过大会让冻结渲染器看到 OOD 调制，可减小 `stage2.latent_dim` 或调小 `kl_beta`/温度。
- 若 CoT-M 含 target 同类图，**文本 SFT 可能泄漏**：warm-start SFT 必须只用 source 域文本。
- `render_with_code` 的 `stage1.tau_peak/tau_soft/anchor_strength` 在 SFT 评测与 Stage2 渲染中一致使用。
- **权重加载**：必须用 `vlm.loader: llava_next` + 仓库 `LLaVA-NeXT`（`vlm.llava_repo`/`LLAVA_NEXT_ROOT`）加载原生 checkpoint（`LlavaQwenForCausalLM`）。`transformers`/`peft` 版本要与该权重及 LLaVA-NeXT 匹配（即 Triad-main 能跑通的那套环境），否则会出现 key 不匹配或注意力后端报错。原生路径下 `attn_implementation` 仅用于是否启用 flash-attn（置 `flash_attention_2` 才开）。
