"""LoRA SFT：用 CoT-M 数据集微调 LLaVA-1.6 / OneVision 7B。

产物是一个“缺陷感知”的 VLM 主干：其隐藏态/注意力更能编码工艺语义与缺陷位置，
供后续 extract 抽取 (h, Z) 调制使用。注意：本步不训练解码器，也不产生像素场。

CoT-M 记录格式（LLaVA 对话）：
    {"id":..., "image":"xxx.png", "subset":..., "gt":0/1,
     "conversations":[{"from":"human","value":"...<image>..."},
                      {"from":"gpt","value":"<think>..</think><location>..</location>..."}]}

显存参考（7B，bf16 + LoRA + gradient checkpointing, batch1, seq~2048）：
    - 全 bf16 LoRA：权重 ~14GB + 激活/优化器 ~10-18GB  -> 建议 >=24GB（A100/4090 24G 可跑）
    - 4-bit QLoRA：约 12-18GB -> 24GB 舒适，部分 16GB 可尝试
    开启 vlm.load_in_4bit=true 即走 QLoRA 路径。
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


def _find_answer(conv: list[dict]) -> tuple[str | None, str | None]:
    human = gpt = None
    for c in conv:
        role = c.get("from", "")
        if role in ("human", "user") and human is None:
            human = c.get("value", "")
        elif role in ("gpt", "assistant") and gpt is None:
            gpt = c.get("value", "")
    return human, gpt


def _resolve_image(rec: dict, image_dir: Path) -> Path | None:
    cands = []
    if rec.get("image"):
        cands.append(image_dir / rec["image"])
    if rec.get("origin_path"):
        cands.append(image_dir / rec["origin_path"])
    for p in cands:
        if p.exists():
            return p
    return None


class CoTMDataset(Dataset):
    def __init__(self, records: list[tuple[str, str, str]], processor, max_len: int):
        self.items = records
        self.processor = processor
        self.max_len = max_len

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        human, gpt, img_path = self.items[idx]
        from PIL import Image
        pil = Image.open(img_path).convert("RGB")
        full = human + gpt
        enc = self.processor(text=full, images=[pil], return_tensors="pt")
        prompt = self.processor(text=human, images=[pil], return_tensors="pt")
        plen = prompt["input_ids"].shape[1]

        ids = enc["input_ids"][0]
        labels = ids.clone()
        labels[:min(plen, labels.numel())] = -100
        if int((labels != -100).sum()) == 0:
            labels[-1] = ids[-1]

        item = {k: (v[0] if torch.is_tensor(v) and v.dim() > 0 else v) for k, v in enc.items()}
        item["input_ids"] = ids
        item["labels"] = labels
        # 截断
        for key in ("input_ids", "labels", "attention_mask"):
            if key in item and torch.is_tensor(item[key]) and item[key].numel() > self.max_len:
                item[key] = item[key][: self.max_len]
        if "pixel_values" in item:
            item["pixel_values"] = enc["pixel_values"][0]
        if "image_sizes" in item:
            item["image_sizes"] = enc["image_sizes"][0]
        return item


def _collate(batch: list[dict]) -> dict:
    pad_id = 0
    maxlen = max(int(b["input_ids"].numel()) for b in batch)
    out = {}
    ids, labels, attn = [], [], []
    for b in batch:
        n = int(b["input_ids"].numel())
        padn = maxlen - n
        ids.append(torch.cat([b["input_ids"], torch.full((padn,), pad_id, dtype=b["input_ids"].dtype)]))
        labels.append(torch.cat([b["labels"], torch.full((padn,), -100, dtype=b["labels"].dtype)]))
        am = b.get("attention_mask", torch.ones(n, dtype=torch.long))
        attn.append(torch.cat([am, torch.zeros(padn, dtype=am.dtype)]))
    out["input_ids"] = torch.stack(ids)
    out["labels"] = torch.stack(labels)
    out["attention_mask"] = torch.stack(attn)
    if "pixel_values" in batch[0]:
        out["pixel_values"] = torch.stack([b["pixel_values"] for b in batch])
    if "image_sizes" in batch[0]:
        out["image_sizes"] = torch.stack([b["image_sizes"] for b in batch])
    return out


def run(cfg) -> None:
    from .vlm_engine import load_vlm

    cotm_json = Path(cfg.get("lora.cotm_json"))
    image_dir = Path(cfg.get("lora.image_dir"))
    if not cotm_json.exists():
        raise FileNotFoundError(f"CoT-M json 不存在: {cotm_json}")
    with open(cotm_json, encoding="utf-8") as fh:
        raw = json.load(fh)

    records = []
    missing_img = 0
    for rec in raw:
        human, gpt = _find_answer(rec.get("conversations", []))
        if not human or gpt is None:
            continue
        img = _resolve_image(rec, image_dir)
        if img is None:
            missing_img += 1
            continue
        records.append((human, gpt, str(img)))
    print(f"[finetune] 可用样本={len(records)}  缺图跳过={missing_img}")
    if not records:
        raise RuntimeError("没有可用 CoT-M 样本（检查 image_dir / 记录 image 字段）")

    random.seed(int(cfg.get("dataset.seed", 0)))
    random.shuffle(records)

    print(f"[finetune] 加载 VLM: {cfg.get('vlm.model_path')} (4bit={cfg.get('vlm.load_in_4bit')})")
    model, processor = load_vlm(cfg, for_training=True)
    model.config.use_cache = False
    if bool(cfg.get("lora.grad_checkpointing", True)):
        try:
            model.gradient_checkpointing_enable()
        except Exception:
            pass

    if bool(cfg.get("vlm.load_in_4bit", False)):
        try:
            from peft import prepare_model_for_kbit_training
            model = prepare_model_for_kbit_training(model)
        except Exception:
            pass

    # 确保有 pad token
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    from peft import LoraConfig, get_peft_model
    lora_cfg = LoraConfig(
        r=int(cfg.get("lora.r", 16)),
        lora_alpha=int(cfg.get("lora.alpha", 32)),
        lora_dropout=float(cfg.get("lora.dropout", 0.05)),
        target_modules=list(cfg.get("lora.target_modules")),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    ds = CoTMDataset(records, processor, int(cfg.get("lora.max_len", 2048)))
    bs = int(cfg.get("lora.batch_size", 1))
    grad_accum = int(cfg.get("lora.grad_accum", 8))
    dl = DataLoader(ds, batch_size=bs, shuffle=True, collate_fn=_collate,
                    num_workers=0, pin_memory=True)

    device = next(model.parameters()).device
    lr = float(cfg.get("lora.lr", 1e-4))
    epochs = int(cfg.get("lora.epochs", 2))
    optim = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    scaler = torch.cuda.amp.GradScaler(enabled=False)
    use_bf16 = str(cfg.get("vlm.dtype", "bfloat16")) == "bfloat16"

    model.train()
    step = 0
    for ep in range(epochs):
        running = 0.0
        n = 0
        optim.zero_grad()
        for i, batch in enumerate(dl):
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(**batch)
                loss = out.loss / grad_accum
            loss.backward()
            running += float(out.loss)
            n += 1
            if (i + 1) % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0)
                optim.step()
                optim.zero_grad()
                step += 1
                if step % 10 == 0:
                    print(f"  ep{ep+1} step{step} loss={running/max(n,1):.4f}")
                    running, n = 0.0, 0
        print(f"[finetune] epoch {ep+1}/{epochs} 平均 loss={running/max(n,1):.4f}")

    save_dir = Path(cfg.get("lora.save_dir"))
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(save_dir))
    processor.save_pretrained(str(save_dir))
    print(f"[finetune] LoRA 已保存: {save_dir}")

    merge_dir = cfg.get("lora.merge_and_save_dir")
    if merge_dir:
        print("[finetune] 合并 LoRA 权重 ...")
        merged = model.merge_and_unload()
        merged.save_pretrained(str(merge_dir))
        processor.save_pretrained(str(merge_dir))
        print(f"[finetune] 合并权重已保存: {merge_dir}")
