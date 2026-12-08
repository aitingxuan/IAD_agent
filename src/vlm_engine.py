"""VLM 引擎（跨域/入环版）。

两种用法：
1) 入环可训练：VLMEncoder.encode(...) 前向保留计算图，融合损失可反传进 LoRA。
2) 冻结特征（消融）：forward_modulation + extract_all 缓存 (h,Z)。

统一产出低维调制：
    h ∈ R^{dout}           全局语义向量（文本 token 末层 hidden 均值）
    Z ∈ R^{M×dout}         区域查询（图 token 隐态池化成 M 个）
绝不生成像素、绝不 generate。
"""
from __future__ import annotations

import json
import math
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


def resolve_dtype(name: str):
    return {"bfloat16": torch.bfloat16, "float16": torch.float16,
            "float32": torch.float32}.get(str(name).lower(), torch.bfloat16)


def get_image_token_id(model) -> int | None:
    cfg = getattr(model, "config", None)
    for attr in ("image_token_index", "image_token_id"):
        v = getattr(cfg, attr, None)
        if v is not None:
            return int(v)
    return None


class Projection:
    """可选随机正交降维（省缓存）。"""

    def __init__(self, d: int, proj_dim: int, cache_dir: Path):
        self.d = d
        self.proj_dim = proj_dim
        self.P: np.ndarray | None = None
        if proj_dim and proj_dim > 0 and proj_dim < d:
            p_path = Path(cache_dir) / "_proj.npz"
            if p_path.exists():
                self.P = np.load(p_path)["P"]
            else:
                g = np.random.default_rng(0)
                raw = g.standard_normal((d, proj_dim)).astype(np.float32)
                q, _ = np.linalg.qr(raw)
                self.P = q.astype(np.float32)
                Path(cache_dir).mkdir(parents=True, exist_ok=True)
                np.savez(p_path, P=self.P)

    def apply(self, x: np.ndarray) -> np.ndarray:
        if self.P is None:
            return x.astype(np.float32)
        return (x.astype(np.float32) @ self.P).astype(np.float32)

    @property
    def out_dim(self) -> int:
        return self.proj_dim if (self.P is not None) else self.d


def _factorize(m: int) -> tuple[int, int]:
    best, gap = (1, m), m
    for a in range(1, int(math.sqrt(m)) + 1):
        if m % a == 0:
            b = m // a
            if abs(a - b) < gap:
                best, gap = (a, b), abs(a - b)
    return best


def _pool_image_tokens(img_hs: torch.Tensor, n_regions: int) -> torch.Tensor:
    n, d = img_hs.shape
    gh = int(round(math.sqrt(n)))
    if gh * gh == n:
        grid = img_hs.reshape(gh, gh, d).permute(2, 0, 1).unsqueeze(0)
        mh, mw = _factorize(n_regions)
        pooled = torch.nn.functional.adaptive_avg_pool2d(grid, (mh, mw))
        return pooled.reshape(d, mh * mw).transpose(0, 1).contiguous()
    x = img_hs.transpose(0, 1).unsqueeze(0)
    pooled = torch.nn.functional.adaptive_avg_pool1d(x, n_regions)
    return pooled.squeeze(0).transpose(0, 1).contiguous()


def build_prompt(process_hint: str = "") -> str:
    ctx = (process_hint.strip() + "\n") if process_hint else ""
    return (
        "Referencing the image and production process below, inspect the product for any defect.\n"
        f"{ctx}Image:\n<image>\n"
        "Reason about which structural region is abnormal and the semantic defect type."
    )


# --------------------------------------------------------------------------- #
# 基础加载
# --------------------------------------------------------------------------- #
def _hidden_size(model) -> int:
    c = getattr(model, "config", None)
    tc = getattr(c, "text_config", None) if c is not None else None
    tc = tc or c
    return int(getattr(tc, "hidden_size", 4096)) if tc is not None else 4096


def _load_base(cfg):
    from transformers import AutoProcessor, AutoModelForVision2Seq
    model_path = cfg.get("vlm.model_path")
    if not model_path:
        raise ValueError("config.vlm.model_path 未配置")
    dtype = resolve_dtype(cfg.get("vlm.dtype", "bfloat16"))
    kwargs = dict(torch_dtype=dtype, trust_remote_code=True)
    if cfg.get("vlm.attn_implementation"):
        kwargs["attn_implementation"] = cfg.get("vlm.attn_implementation")
    if bool(cfg.get("vlm.load_in_4bit", False)):
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=dtype,
            bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    kwargs["device_map"] = "auto"
    try:
        model = AutoModelForVision2Seq.from_pretrained(model_path, **kwargs)
    except Exception:
        from transformers import AutoModel
        model = AutoModel.from_pretrained(model_path, **kwargs)
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    return model, processor


def load_vlm(cfg, for_training: bool = False, lora_dir: str | None = None):
    """冻结/推理用：返回 (model, processor)，可选挂已训练 LoRA。"""
    model, processor = _load_base(cfg)
    if lora_dir:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, lora_dir)
    if not for_training:
        model.eval()
    return model, processor


# --------------------------------------------------------------------------- #
# 冻结特征抽取（cached 消融 / extract）
# --------------------------------------------------------------------------- #
def forward_modulation(model, processor, image_rgb: np.ndarray, text: str,
                       n_regions: int, projection: Projection | None = None):
    from PIL import Image
    with torch.no_grad():
        pil = Image.fromarray(image_rgb.astype(np.uint8))
        inputs = processor(text=text, images=[pil], return_tensors="pt")
        dev = next(model.parameters()).device
        inputs = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in inputs.items()}
        out = model(**inputs, output_hidden_states=True)
        hs = out.hidden_states[-1][0]
        ids = inputs["input_ids"][0]
        img_id = get_image_token_id(model)
        img_mask = (ids == img_id) if img_id is not None else torch.zeros_like(ids, dtype=torch.bool)
        pad = getattr(processor.tokenizer, "pad_token_id", None)
        valid = torch.ones_like(ids, dtype=torch.bool)
        if pad is not None:
            valid &= ids != pad
        tmask = valid & (~img_mask)
        h = hs[tmask].mean(0) if tmask.any() else hs[-1]
        img_hs = hs[img_mask] if img_mask.any() else hs
        Z = _pool_image_tokens(img_hs.float(), int(n_regions))
    h_np, Z_np = h.float().cpu().numpy(), Z.float().cpu().numpy()
    if projection is not None:
        h_np, Z_np = projection.apply(h_np[None])[0], projection.apply(Z_np)
    return h_np.astype(np.float32), Z_np.astype(np.float32)


def _safe(stem: str) -> str:
    return stem.replace("\\", "_").replace("/", "_")


def mod_path(cache_dir: Path, cat: str, stem: str) -> Path:
    return Path(cache_dir) / cat / f"{_safe(stem)}.npz"


def read_mod_meta(cache_dir: Path) -> dict | None:
    p = Path(cache_dir) / "_meta.json"
    if p.exists():
        with open(p, encoding="utf-8") as fh:
            return json.load(fh)
    return None


def load_modulation(cache_dir: Path, cat: str, stem: str):
    p = mod_path(cache_dir, cat, stem)
    if not p.exists():
        return None
    d = np.load(p)
    return d["h"].astype(np.float32), d["Z"].astype(np.float32)


def extract_all(cfg) -> None:
    """冻结特征缓存（仅 cached 消融需要）。在能装下 7B 的设备上跑。"""
    from .data_io import load_domain, resolve_target_categories, load_source, list_categories
    cache_dir = cfg.path_of("paths.mod_cache_dir")
    cache_dir.mkdir(parents=True, exist_ok=True)
    dumps_dir = cfg.path_of("paths.dumps_dir")
    experts = list(cfg.dataset.experts)
    size = int(cfg.dataset.size)
    n_regions = int(cfg.get("vlm.n_region_queries", 64))
    proj_dim = int(cfg.get("vlm.proj_dim", 0))
    text = build_prompt(str(cfg.get("vlm.process_hint", "") or ""))

    src = load_source(cfg)
    tgt = load_domain(dumps_dir, resolve_target_categories(cfg, list_categories(dumps_dir)),
                      experts, size, True)

    print(f"[extract] loading VLM: {cfg.get('vlm.model_path')}  lora={cfg.get('vlm.lora_dir') or None}")
    model, processor = load_vlm(cfg, for_training=False, lora_dir=cfg.get("vlm.lora_dir") or None)

    projection = None
    modality_dim = None
    for cat, samples in {**src, **tgt}.items():
        out_dir = cache_dir / cat
        out_dir.mkdir(parents=True, exist_ok=True)
        for i, s in enumerate(samples):
            if s.rgb is None:
                continue
            if projection is None:
                h0, Z0 = forward_modulation(model, processor, s.rgb, text, n_regions, None)
                projection = Projection(h0.shape[0], proj_dim, cache_dir)
                modality_dim = projection.out_dim
                print(f"[extract] d={h0.shape[0]} proj_dim={proj_dim} out_dim={modality_dim}")
            h, Z = forward_modulation(model, processor, s.rgb, text, n_regions, projection)
            np.savez(mod_path(cache_dir, cat, s.stem), h=h, Z=Z)

    with open(cache_dir / "_meta.json", "w", encoding="utf-8") as fh:
        json.dump({"d_mod": modality_dim, "n_regions": n_regions,
                   "proj_dim": proj_dim, "experts": experts}, fh, ensure_ascii=False, indent=2)
    print(f"[extract] 完成 -> {cache_dir}")


# --------------------------------------------------------------------------- #
# 入环可训练编码器
# --------------------------------------------------------------------------- #
class VLMEncoder(nn.Module):
    def __init__(self, cfg, for_training: bool = False, attach_lora: bool = True,
                 lora_dir: str | None = None):
        super().__init__()
        self.cfg = cfg
        self.debug_stub = bool(cfg.get("vlm.debug_stub", False))
        self.n_regions = int(cfg.get("vlm.n_region_queries", 64))
        self.proj_dim = int(cfg.get("vlm.proj_dim", 0))
        self.text = build_prompt(str(cfg.get("vlm.process_hint", "") or ""))
        self._model = None
        self._processor = None

        if self.debug_stub:
            d = int(cfg.get("vlm.stub_dim", 256))
            self.trunk = nn.Sequential(
                nn.Conv2d(3, 64, 7, 4, 3), nn.ReLU(inplace=True),
                nn.Conv2d(64, 128, 3, 2, 1), nn.ReLU(inplace=True),
                nn.Conv2d(128, d, 3, 2, 1), nn.ReLU(inplace=True),
            )
            self._d = d
        else:
            model, processor = _load_base(cfg)
            if attach_lora:
                from peft import LoraConfig, get_peft_model
                lcfg = LoraConfig(
                    r=int(cfg.get("lora.r", 16)),
                    lora_alpha=int(cfg.get("lora.alpha", 32)),
                    lora_dropout=float(cfg.get("lora.dropout", 0.05)),
                    target_modules=list(cfg.get("lora.target_modules")),
                    bias="none", task_type="CAUSAL_LM",
                )
                model = get_peft_model(model, lcfg)
                if bool(cfg.get("lora.grad_checkpointing", True)):
                    try:
                        model.gradient_checkpointing_enable()
                    except Exception:
                        pass
            elif lora_dir:
                from peft import PeftModel
                model = PeftModel.from_pretrained(model, lora_dir)
            self._model = model
            self._processor = processor
            self._d = _hidden_size(model)

        if self.proj_dim and 0 < self.proj_dim < self._d:
            g = torch.Generator().manual_seed(0)
            q, _ = torch.linalg.qr(torch.randn(self._d, self.proj_dim, generator=g))
            self.register_buffer("proj", q)
        else:
            self.register_buffer("proj", None)

    @property
    def out_dim(self) -> int:
        return self.proj.shape[1] if self.proj is not None else self._d

    def to_device(self, device):
        if self.debug_stub:
            self.to(device)

    def trainable_parameters(self):
        if self.debug_stub:
            return list(self.parameters())
        if self._model is None:
            return []
        return [p for p in self._model.parameters() if p.requires_grad]

    def trainable_state(self) -> dict:
        if self.debug_stub:
            return {k: v.detach().cpu() for k, v in self.state_dict().items()}
        return {k: v.detach().cpu() for k, v in self._model.state_dict().items() if "lora_" in k}

    def load_trainable_state(self, sd: dict) -> None:
        if not sd:
            return
        if self.debug_stub:
            self.load_state_dict(sd, strict=False)
        else:
            self._model.load_state_dict(sd, strict=False)

    def _encode_stub(self, images: list[np.ndarray], device):
        x = torch.stack([
            torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1).float() / 255.0
            for im in images
        ]).to(device)
        fm = self.trunk(x)                       # (B,d,h,w)
        h = fm.mean(dim=(2, 3))                  # (B,d)
        mh, mw = _factorize(self.n_regions)
        Z = torch.nn.functional.adaptive_avg_pool2d(fm, (mh, mw)).flatten(2).transpose(1, 2)
        return h, Z                              # (B,d),(B,M,d)

    def _encode_real(self, images: list[np.ndarray], with_grad: bool):
        from PIL import Image
        ctx = nullcontext() if with_grad else torch.no_grad()
        hs, Zs = [], []
        with ctx:
            dev = next(self._model.parameters()).device
            for im in images:
                pil = Image.fromarray(np.asarray(im, dtype=np.uint8))
                inp = self._processor(text=self.text, images=[pil], return_tensors="pt")
                inp = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in inp.items()}
                out = self._model(**inp, output_hidden_states=True)
                hidden = out.hidden_states[-1][0]
                ids = inp["input_ids"][0]
                iid = get_image_token_id(self._model)
                img_mask = (ids == iid) if iid is not None else torch.zeros_like(ids, dtype=torch.bool)
                pad = getattr(self._processor.tokenizer, "pad_token_id", None)
                valid = torch.ones_like(ids, dtype=torch.bool)
                if pad is not None:
                    valid &= ids != pad
                tmask = valid & (~img_mask)
                hh = hidden[tmask].mean(0) if tmask.any() else hidden[-1]
                ihs = hidden[img_mask] if img_mask.any() else hidden
                hs.append(hh)
                Zs.append(_pool_image_tokens(ihs.float(), self.n_regions))
            h = torch.stack(hs, 0)
            Z = torch.stack(Zs, 0)
        return h, Z

    def encode(self, images: list[np.ndarray], device, with_grad: bool = False):
        if not images:
            return None
        if self.debug_stub:
            h, Z = self._encode_stub(images, device)
        else:
            h, Z = self._encode_real(images, with_grad)
        if self.proj is not None:
            h = h @ self.proj
            Z = Z @ self.proj
        return {"h": h, "Z": Z}

