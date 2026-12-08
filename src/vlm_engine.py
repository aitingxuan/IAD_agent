"""VLM 引擎（跨域/入环版）——支持 LLaVA-NeXT 原生权重 / HF / stub 三种加载。

★ 关键（与 Triad-main 一致，解决"权重接不进来"的问题）：
  LLaVA-1.6 OneVision 的权重是 **LLaVA-NeXT 原生格式**（LlavaQwenForCausalLM）。
  必须用仓库自带的 `llava.model.builder.load_pretrained_model` 加载，并用
  `process_images` + `tokenizer_image_token` + `IMAGE_TOKEN_INDEX` 预处理；
  **不能**用 HF 的 AutoModelForVision2Seq / LlavaOnevisionForConditionalGeneration，
  因为那份 checkpoint 的 key/结构与 HF 版不一致（Triad-main 里已明确踩过这个坑）。
  若确有 HF 版权重，可设 vlm.loader: "hf" 走旧路径。

两种用法：
1) 入环可训练：VLMEncoder.encode(...) 前向保留计算图，融合损失可反传进 LoRA。
2) 冻结特征（消融）：forward_modulation + extract_all 缓存 (h,Z)。

统一产出低维调制（只做一次前向取 hidden_states，绝不生成像素/不 generate）：
    h ∈ R^d           全局语义（文本 token 末层 hidden 均值）
    Z ∈ R^{M×d}       区域查询（图像 token 末层 hidden 池化成 M 个）
"""
from __future__ import annotations

import json
import math
import os
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


# --------------------------------------------------------------------------- #
# 通用小工具
# --------------------------------------------------------------------------- #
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


def _hidden_size(model) -> int:
    cfg = getattr(model, "config", None)
    for path in (("text_config", "hidden_size"), ("llm_config", "hidden_size"),
                 ("hidden_size",)):
        cur = cfg
        for k in path:
            cur = getattr(cur, k, None)
            if cur is None:
                break
        if isinstance(cur, int):
            return int(cur)
    for sub in ("language_model", "model"):
        c = getattr(getattr(model, sub, None), "config", None)
        hs = getattr(c, "hidden_size", None)
        if isinstance(hs, int):
            return int(hs)
    lmh = getattr(model, "lm_head", None)
    if lmh is not None and hasattr(lmh, "out_features"):
        return int(lmh.out_features)
    return 3584


def _model_device_dtype(model):
    try:
        p = next(model.parameters())
        return p.device, p.dtype
    except StopIteration:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu"), torch.float16


def _unwrap_model(model):
    """去掉 peft 包装拿到底层 LlavaQwen 模型。"""
    m = model
    for attr in ("base_model", "model"):
        inner = getattr(m, attr, None)
        if inner is not None and inner is not m:
            m = inner
    return m


def _get_vision_tower(model):
    base = _unwrap_model(model)
    fn = getattr(base, "get_vision_tower", None)
    if callable(fn):
        try:
            return fn()
        except Exception:
            return None
    return None


# --------------------------------------------------------------------------- #
# 冻结特征抽取缓存
# --------------------------------------------------------------------------- #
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


# --------------------------------------------------------------------------- #
# LLaVA-NeXT 原生加载 & 预处理（与 Triad-main SimpleModelWrapper 对齐）
# --------------------------------------------------------------------------- #
def _setup_llava_path(cfg):
    repo = os.environ.get("LLAVA_NEXT_ROOT") or cfg.get("vlm.llava_repo")
    if repo:
        repo = str(repo)
        if os.path.isdir(repo) and repo not in sys.path:
            sys.path.insert(0, repo)


def _select_template(model_name: str) -> str:
    name = (model_name or "").lower()
    if "llava" in name:
        if "llama-2" in name:
            return "llava_llama_2"
        if "qwen" in name:
            return "qwen_1_5"
        if "onevision" in name or "-ov" in name:
            # LLaVA-OneVision 底座是 Qwen2，用 qwen_1_5 模板
            return "qwen_1_5"
        if "mistral" in name or "mixtral" in name:
            return "mistral_instruct"
        if "v1" in name:
            return "llava_v1"
        return "llava_v0"
    if "qwen" in name:
        return "qwen_1_5"
    return "vicuna_v1"


def _conv_name(cfg, model_name: str) -> str:
    over = cfg.get("vlm.conv_template")
    if over:
        return str(over)
    return _select_template(os.path.basename(str(model_name).rstrip("/")))


def build_prompt(process_hint: str = "") -> str:
    ctx = (process_hint.strip() + "\n") if process_hint else ""
    return (
        "Referencing the image and production process below, inspect the product for any defect.\n"
        f"{ctx}"
        "Reason about which structural region is abnormal and the semantic defect type."
    )


def _build_prompt_text(tokenizer, conv_name, instruction, mm_ise):
    from llava.constants import (DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN,
                                 DEFAULT_IM_END_TOKEN)
    from llava.conversation import conv_templates
    tmpl = conv_name if conv_name in conv_templates else "qwen_1_5"
    conv = conv_templates[tmpl].copy()
    body = DEFAULT_IMAGE_TOKEN + "\n" + instruction
    if mm_ise:
        body = body.replace(
            DEFAULT_IMAGE_TOKEN,
            DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN)
    conv.append_message(conv.roles[0], body)
    conv.append_message(conv.roles[1], None)
    return conv.get_prompt()


def _prepare_next(model, tokenizer, image_processor, pil, instruction,
                  conv_name, mm_ise, image_aspect_ratio=None):
    from llava.mm_utils import process_images, tokenizer_image_token
    from llava.constants import IMAGE_TOKEN_INDEX
    dev, dt = _model_device_dtype(model)
    prompt = _build_prompt_text(tokenizer, conv_name, instruction, mm_ise)
    image_sizes = [pil.size]
    kw = dict(return_bboxes=True)
    if image_aspect_ratio:
        kw["overwrite_img_asp"] = str(image_aspect_ratio)
    images, roi = process_images([pil], image_processor, model.config, **kw)
    if isinstance(images, list):
        images = [im.to(dev, dtype=dt) for im in images]
    else:
        images = images.to(dev, dtype=dt)
    image_args = {"images": images, "image_sizes": image_sizes, "roi_bboxes": roi}
    input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX,
                                      return_tensors="pt").unsqueeze(0).to(dev)
    return input_ids, image_args, IMAGE_TOKEN_INDEX


def _extract_hidden_next(model, input_ids, image_args, n_regions, image_token_index):
    out = model(input_ids=input_ids, **image_args,
                output_hidden_states=True, return_dict=True, use_cache=False)
    hs = out.hidden_states[-1][0]          # (L, d)
    ids = input_ids[0]
    pos = (ids == image_token_index).nonzero(as_tuple=True)[0]
    if pos.numel() > 0:
        p = int(pos[0])
        T = int(ids.shape[0])
        L = int(hs.shape[0])
        F = max(L - (T - int(pos.numel())), 1)     # 被展开插入的图像 token 数
        p2 = min(p + F, L)
        img_hs = hs[p:p2]
        ths = torch.cat([hs[:p], hs[p2:]], dim=0)
        h = ths.mean(0) if ths.shape[0] > 0 else hs[-1]
        Z = _pool_image_tokens(img_hs.float(), int(n_regions))
    else:
        h = hs.mean(0)
        Z = _pool_image_tokens(hs.float(), int(n_regions))
    return h, Z.to(dtype=h.dtype)


def _extract_hidden_hf(model, processor, pil, text, n_regions):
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
    return h, Z.to(dtype=h.dtype)


# --------------------------------------------------------------------------- #
# 基础加载（返回统一 bundle）
# --------------------------------------------------------------------------- #
def _load_next(cfg) -> dict:
    _setup_llava_path(cfg)
    from llava.model.builder import load_pretrained_model
    model_path = cfg.get("vlm.model_path")
    if not model_path:
        raise ValueError("config.vlm.model_path 未配置")
    model_path = str(model_path).rstrip("/")
    model_name = os.path.basename(model_path)
    load_4bit = bool(cfg.get("vlm.load_in_4bit", False))
    use_flash = str(cfg.get("vlm.attn_implementation", "")).lower() in (
        "flash_attention_2", "flash-attn", "flash_attn")
    ow = {}
    iar = cfg.get("vlm.image_aspect_ratio")
    if iar:
        ow["image_aspect_ratio"] = str(iar)
    device = str(cfg.get("vlm.device", "cuda:0"))
    tokenizer, model, image_processor, _ = load_pretrained_model(
        model_path, None, model_name, False, load_4bit,
        device=device, use_flash_attn=use_flash, overwrite_config=ow)
    if not load_4bit:
        try:
            model = model.to(resolve_dtype(cfg.get("vlm.dtype", "bfloat16")))
        except Exception:
            pass
    mm_ise = bool(getattr(model.config, "mm_use_im_start_end", False))
    return {"loader": "next", "model": model, "tokenizer": tokenizer,
            "image_processor": image_processor, "conv_template": _conv_name(cfg, model_name),
            "mm_ise": mm_ise, "model_name": model_name}


def _load_hf(cfg) -> dict:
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
    kwargs["device_map"] = cfg.get("vlm.device", "auto") if cfg.get("vlm.device") else "auto"
    try:
        model = AutoModelForVision2Seq.from_pretrained(model_path, **kwargs)
    except Exception:
        from transformers import AutoModel
        model = AutoModel.from_pretrained(model_path, **kwargs)
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    return {"loader": "hf", "model": model, "processor": processor,
            "tokenizer": processor.tokenizer, "image_processor": None,
            "conv_template": None, "mm_ise": False,
            "model_name": os.path.basename(str(model_path).rstrip("/"))}


def _is_hf(cfg) -> bool:
    return str(cfg.get("vlm.loader", "llava_next")).lower() == "hf"


def _load_base(cfg) -> dict:
    return _load_hf(cfg) if _is_hf(cfg) else _load_next(cfg)


def load_vlm(cfg, for_training: bool = False, lora_dir: str | None = None) -> dict:
    """冻结/推理用：返回 bundle（含 model/tokenizer/...），可选挂已训练 LoRA。"""
    bundle = _load_base(cfg)
    if lora_dir:
        from peft import PeftModel
        bundle["model"] = PeftModel.from_pretrained(bundle["model"], lora_dir)
    if not for_training:
        bundle["model"].eval()
    return bundle


# --------------------------------------------------------------------------- #
# 冻结特征抽取（cached 消融 / extract）
# --------------------------------------------------------------------------- #
def forward_modulation(bundle: dict, image_rgb: np.ndarray, text: str,
                       n_regions: int, projection: Projection | None = None):
    from PIL import Image
    model = bundle["model"]
    pil = Image.fromarray(np.asarray(image_rgb, np.uint8))
    with torch.no_grad():
        if bundle["loader"] == "next":
            input_ids, image_args, idx = _prepare_next(
                model, bundle["tokenizer"], bundle["image_processor"], pil, text,
                bundle["conv_template"], bundle["mm_ise"])
            h, Z = _extract_hidden_next(model, input_ids, image_args, n_regions, idx)
        else:
            txt = text if "<image>" in text else ("<image>\n" + text)
            h, Z = _extract_hidden_hf(model, bundle["processor"], pil, txt, n_regions)
    h_np, Z_np = h.float().cpu().numpy(), Z.float().cpu().numpy()
    if projection is not None:
        h_np, Z_np = projection.apply(h_np[None])[0], projection.apply(Z_np)
    return h_np.astype(np.float32), Z_np.astype(np.float32)


def extract_all(cfg) -> None:
    """冻结特征缓存（仅 cached 消融需要）。在能装下 7B 的设备上跑。"""
    from .data_io import (load_domain, resolve_target_categories, load_source,
                          list_categories)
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

    print(f"[extract] loading VLM: {cfg.get('vlm.model_path')}  loader={cfg.get('vlm.loader','llava_next')}")
    bundle = load_vlm(cfg, for_training=False, lora_dir=cfg.get("vlm.lora_dir") or None)

    projection = None
    modality_dim = None
    for cat, samples in {**src, **tgt}.items():
        out_dir = cache_dir / cat
        out_dir.mkdir(parents=True, exist_ok=True)
        for s in samples:
            if s.rgb is None:
                continue
            if projection is None:
                h0, _ = forward_modulation(bundle, s.rgb, text, n_regions, None)
                projection = Projection(h0.shape[0], proj_dim, cache_dir)
                modality_dim = projection.out_dim
                print(f"[extract] d={h0.shape[0]} proj_dim={proj_dim} out_dim={modality_dim}")
            h, Z = forward_modulation(bundle, s.rgb, text, n_regions, projection)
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
        self.instruction = build_prompt(str(cfg.get("vlm.process_hint", "") or ""))
        self.image_aspect_ratio = cfg.get("vlm.image_aspect_ratio") or None
        self._model = None
        self._processor = None
        self._tokenizer = None
        self._image_processor = None
        self._conv = None
        self._mm_ise = False

        if self.debug_stub:
            self.loader = "stub"
            d = int(cfg.get("vlm.stub_dim", 256))
            self.trunk = nn.Sequential(
                nn.Conv2d(3, 64, 7, 4, 3), nn.ReLU(inplace=True),
                nn.Conv2d(64, 128, 3, 2, 1), nn.ReLU(inplace=True),
                nn.Conv2d(128, d, 3, 2, 1), nn.ReLU(inplace=True),
            )
            self._d = d
        else:
            bundle = _load_base(cfg)
            self.loader = bundle["loader"]
            self._model = bundle["model"]
            self._tokenizer = bundle["tokenizer"]
            self._image_processor = bundle["image_processor"]
            self._conv = bundle["conv_template"]
            self._mm_ise = bundle["mm_ise"]
            if self.loader == "hf":
                self._processor = bundle["processor"]
            if lora_dir or attach_lora:
                if for_training and bool(cfg.get("vlm.load_in_4bit", False)):
                    try:
                        from peft import prepare_model_for_kbit_training
                        self._model = prepare_model_for_kbit_training(self._model)
                    except Exception:
                        pass
                if lora_dir:
                    from peft import PeftModel
                    self._model = PeftModel.from_pretrained(self._model, lora_dir)
                else:
                    from peft import LoraConfig, get_peft_model
                    lcfg = LoraConfig(
                        r=int(cfg.get("lora.r", 16)),
                        lora_alpha=int(cfg.get("lora.alpha", 32)),
                        lora_dropout=float(cfg.get("lora.dropout", 0.05)),
                        target_modules=list(cfg.get("lora.target_modules")),
                        bias="none", task_type="CAUSAL_LM",
                    )
                    self._model = get_peft_model(self._model, lcfg)
                if for_training and bool(cfg.get("lora.grad_checkpointing", True)):
                    for fn in ("gradient_checkpointing_enable", "enable_input_require_grads"):
                        try:
                            getattr(self._model, fn)()
                        except Exception:
                            pass
                if bool(cfg.get("vlm.freeze_vision_tower", True)):
                    vt = _get_vision_tower(self._model)
                    if vt is not None:
                        for p in vt.parameters():
                            p.requires_grad_(False)
            self._d = _hidden_size(self._model)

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
            return
        if self._model is None:
            return
        try:
            self._model.to(device)
        except Exception:
            pass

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

    def _encode_next(self, images: list[np.ndarray], with_grad: bool):
        from PIL import Image
        ctx = nullcontext() if with_grad else torch.no_grad()
        hs, Zs = [], []
        with ctx:
            for im in images:
                pil = Image.fromarray(np.asarray(im, dtype=np.uint8))
                input_ids, image_args, idx = _prepare_next(
                    self._model, self._tokenizer, self._image_processor, pil,
                    self.instruction, self._conv, self._mm_ise, self.image_aspect_ratio)
                h, Z = _extract_hidden_next(self._model, input_ids, image_args,
                                            self.n_regions, idx)
                hs.append(h)
                Zs.append(Z)
            h = torch.stack(hs, 0)
            Z = torch.stack(Zs, 0)
        return h, Z

    def _encode_hf(self, images: list[np.ndarray], with_grad: bool):
        from PIL import Image
        ctx = nullcontext() if with_grad else torch.no_grad()
        text = self.instruction if "<image>" in self.instruction else ("<image>\n" + self.instruction)
        hs, Zs = [], []
        with ctx:
            for im in images:
                pil = Image.fromarray(np.asarray(im, dtype=np.uint8))
                h, Z = _extract_hidden_hf(self._model, self._processor, pil, text, self.n_regions)
                hs.append(h)
                Zs.append(Z)
            h = torch.stack(hs, 0)
            Z = torch.stack(Zs, 0)
        return h, Z

    def encode(self, images: list[np.ndarray], device, with_grad: bool = False):
        if not images:
            return None
        if self.loader == "stub":
            h, Z = self._encode_stub(images, device)
        elif self.loader == "hf":
            h, Z = self._encode_hf(images, with_grad)
        else:
            h, Z = self._encode_next(images, with_grad)
        if self.proj is not None:
            p = self.proj.to(dtype=h.dtype, device=h.device)
            h = h @ p
            Z = Z @ p
        return {"h": h, "Z": Z}
