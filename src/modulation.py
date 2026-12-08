"""调制来源抽象：identity / cached / inloop。

- identity : 无调制（纯 M1 消融）。
- cached   : 读冻结 (h,Z) 缓存（冻结特征消融，需先 extract）。
- inloop   : VLM 入环，前向保留计算图，可反传进 LoRA（主方法）。
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from .data_io import Sample
from .vlm_engine import VLMEncoder, load_modulation, read_mod_meta


class IdentityProvider:
    mode = "identity"

    def __init__(self, n_regions: int = 8):
        self.out_dim = 8
        self.n_regions = n_regions

    def encode(self, samples: list[Sample], device, with_grad=False):
        return None

    def trainable_parameters(self):
        return []

    def train(self, m=True):
        pass

    def eval(self):
        pass

    def to_device(self, device):
        pass

    def trainable_state(self):
        return {}

    def load_trainable_state(self, sd):
        pass


class CachedProvider:
    mode = "cached"

    def __init__(self, cfg):
        self.cache_dir = cfg.path_of("paths.mod_cache_dir")
        meta = read_mod_meta(self.cache_dir)
        if meta is None:
            raise SystemExit("cached 模式需要先 `extract` 生成调制缓存")
        self.out_dim = int(meta["d_mod"])
        self.n_regions = int(meta["n_regions"])

    def encode(self, samples: list[Sample], device, with_grad=False):
        hs, Zs = [], []
        for s in samples:
            got = load_modulation(self.cache_dir, s.cat, s.stem)
            if got is None:
                hs.append(np.zeros(self.out_dim, np.float32))
                Zs.append(np.zeros((self.n_regions, self.out_dim), np.float32))
            else:
                hs.append(got[0])
                Zs.append(got[1])
        return {"h": torch.from_numpy(np.stack(hs)).to(device),
                "Z": torch.from_numpy(np.stack(Zs)).to(device)}

    def trainable_parameters(self):
        return []

    def train(self, m=True):
        pass

    def eval(self):
        pass

    def to_device(self, device):
        pass

    def trainable_state(self):
        return {}

    def load_trainable_state(self, sd):
        pass


class InLoopProvider:
    mode = "inloop"

    def __init__(self, cfg, device, attach_lora=True, training=True, lora_dir=None):
        self.encoder = VLMEncoder(cfg, for_training=training, attach_lora=attach_lora,
                                  lora_dir=lora_dir)
        self.encoder.to_device(device)
        self.out_dim = self.encoder.out_dim
        self.n_regions = self.encoder.n_regions
        if not training and not self.encoder.debug_stub:
            self.encoder.eval()

    def encode(self, samples: list[Sample], device, with_grad=False):
        images = [s.rgb for s in samples]
        if any(im is None for im in images):
            raise RuntimeError("inloop 模式要求每个样本都有 RGB（检查 dumps 的 path 字段）")
        return self.encoder.encode(images, device, with_grad=with_grad)

    def trainable_parameters(self):
        return self.encoder.trainable_parameters()

    def train(self, m=True):
        if not self.encoder.debug_stub:
            self.encoder.train(m)

    def eval(self):
        if not self.encoder.debug_stub:
            self.encoder.eval()

    def to_device(self, device):
        self.encoder.to_device(device)

    def trainable_state(self):
        return self.encoder.trainable_state()

    def load_trainable_state(self, sd):
        self.encoder.load_trainable_state(sd)


def make_train_provider(cfg, device):
    mode = str(cfg.get("vlm.mode", "inloop"))
    if mode == "identity":
        return IdentityProvider(int(cfg.get("vlm.n_region_queries", 64)))
    if mode == "cached":
        return CachedProvider(cfg)
    return InLoopProvider(cfg, device, attach_lora=True, training=True)


def make_eval_provider(cfg, device, attach_lora=True, lora_dir=None):
    mode = str(cfg.get("vlm.mode", "inloop"))
    if mode == "identity":
        return IdentityProvider(int(cfg.get("vlm.n_region_queries", 64)))
    if mode == "cached":
        return CachedProvider(cfg)
    return InLoopProvider(cfg, device, attach_lora=attach_lora, training=False, lora_dir=lora_dir)


# --------------------------------------------------------------------------- #
# Stage2 调制策略（低维高斯扰动；固定随机基底）
# --------------------------------------------------------------------------- #
class ModPolicy(nn.Module):
    def __init__(self, d_mod: int, latent_dim: int):
        super().__init__()
        self.latent_dim = latent_dim
        self.mlp = nn.Sequential(
            nn.Linear(d_mod, 128), nn.ReLU(inplace=True),
            nn.Linear(128, 2 * latent_dim),
        )
        g = torch.Generator().manual_seed(1234)
        self.register_buffer("Wh", torch.randn(latent_dim, d_mod, generator=g) / math.sqrt(latent_dim))
        self.register_buffer("Wz", torch.randn(latent_dim, d_mod, generator=g) / math.sqrt(latent_dim))

    def forward(self, h):  # h:(B,d) -> mu,logstd : (B,r)
        out = self.mlp(h)
        mu, logstd = out.chunk(2, dim=-1)
        return mu, logstd.clamp(-5.0, 2.0)

    def perturb(self, z, h, Z):
        """z:(r,) or (G,r); h:(d,); Z:(M,d) -> (G,d),(G,M,d)。"""
        z = z if z.dim() == 2 else z.unsqueeze(0)
        return h.unsqueeze(0) + z @ self.Wh, Z.unsqueeze(0) + (z @ self.Wz).unsqueeze(1)

    @torch.no_grad()
    def apply_to_batch(self, mod):
        """mod:{h:(B,d),Z:(B,M,d)} -> 用 mean 扰动后的 mod。"""
        mu, _ = self.forward(mod["h"])            # (B,r)
        return {"h": mod["h"] + mu @ self.Wh,      # (B,d)
                "Z": mod["Z"] + (mu @ self.Wz).unsqueeze(1)}


def gauss_logp(z, mu, logstd):
    std = logstd.exp()
    return (-0.5 * ((z - mu) / std) ** 2 - logstd - 0.5 * math.log(2 * math.pi)).sum(-1)
