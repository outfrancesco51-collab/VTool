"""
PyTorch vision towers for vtool-VL-S/M/XL/XXL (architecture only).

These modules define complex multi-scale vision transformers suitable for
subject/scene/object ranking. They do NOT load or download weights unless the
caller passes an explicit state_dict / path.

torch is optional — import fails soft when missing (CI without GPU stacks).
No facial recognition heads.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except Exception:  # pragma: no cover
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore
    HAS_TORCH = False


@dataclass(frozen=True)
class TowerConfig:
    name: str
    params_b: float
    embed_dim: int
    depth: int
    num_heads: int
    mlp_ratio: float
    patch_size: int
    img_size: int
    drop_path: float


CONFIGS: Dict[str, TowerConfig] = {
    "S": TowerConfig("VToolVisionTransformerS", 3.0, 768, 12, 12, 4.0, 16, 224, 0.05),
    "M": TowerConfig("VToolVisionTransformerM", 8.0, 1024, 24, 16, 4.0, 14, 336, 0.1),
    "XL": TowerConfig("VToolVisionTransformerXL", 32.0, 1664, 48, 16, 4.37, 14, 448, 0.15),
    "XXL": TowerConfig("VToolVisionTransformerXXL", 70.0, 2048, 80, 16, 4.0, 14, 560, 0.2),
}


if HAS_TORCH:

    class DropPath(nn.Module):
        def __init__(self, p: float = 0.0):
            super().__init__()
            self.p = p

        def forward(self, x):
            if not self.training or self.p == 0.0:
                return x
            keep = 1 - self.p
            shape = (x.shape[0],) + (1,) * (x.ndim - 1)
            mask = x.new_empty(shape).bernoulli_(keep)
            return x * mask / keep

    class MLP(nn.Module):
        def __init__(self, dim: int, ratio: float):
            super().__init__()
            hidden = int(dim * ratio)
            self.fc1 = nn.Linear(dim, hidden)
            self.fc2 = nn.Linear(hidden, dim)
            self.act = nn.GELU()

        def forward(self, x):
            return self.fc2(self.act(self.fc1(x)))

    class Attention(nn.Module):
        def __init__(self, dim: int, heads: int):
            super().__init__()
            self.heads = heads
            self.scale = (dim // heads) ** -0.5
            self.qkv = nn.Linear(dim, dim * 3)
            self.proj = nn.Linear(dim, dim)

        def forward(self, x):
            B, N, C = x.shape
            qkv = self.qkv(x).reshape(B, N, 3, self.heads, C // self.heads)
            qkv = qkv.permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            attn = (q @ k.transpose(-2, -1)) * self.scale
            attn = attn.softmax(dim=-1)
            x = (attn @ v).transpose(1, 2).reshape(B, N, C)
            return self.proj(x)

    class Block(nn.Module):
        def __init__(self, dim: int, heads: int, mlp_ratio: float, drop_path: float):
            super().__init__()
            self.norm1 = nn.LayerNorm(dim)
            self.attn = Attention(dim, heads)
            self.drop_path = DropPath(drop_path)
            self.norm2 = nn.LayerNorm(dim)
            self.mlp = MLP(dim, mlp_ratio)

        def forward(self, x):
            x = x + self.drop_path(self.attn(self.norm1(x)))
            x = x + self.drop_path(self.mlp(self.norm2(x)))
            return x

    class PatchEmbed(nn.Module):
        def __init__(self, img_size: int, patch: int, dim: int):
            super().__init__()
            self.proj = nn.Conv2d(3, dim, kernel_size=patch, stride=patch)
            self.num_patches = (img_size // patch) ** 2

        def forward(self, x):
            x = self.proj(x)  # B,C,H,W
            return x.flatten(2).transpose(1, 2)

    class MultiScaleFusion(nn.Module):
        """Fuse global CLS with local patch tokens for subject/scene cues."""

        def __init__(self, dim: int):
            super().__init__()
            self.subject = nn.Linear(dim, dim)
            self.scene = nn.Linear(dim, dim)
            self.gate = nn.Sequential(nn.Linear(dim * 2, dim), nn.Sigmoid())

        def forward(self, cls_tok, patch_mean):
            s = self.subject(cls_tok)
            c = self.scene(patch_mean)
            g = self.gate(torch.cat([s, c], dim=-1))
            return g * s + (1 - g) * c

    class VToolVisionTransformer(nn.Module):
        """Complex vision tower: patch embed → deep ViT → multi-scale fusion.

        Output heads (no identity):
          - subject embedding
          - scene embedding
          - optional OCR/text projection slot
        """

        def __init__(self, cfg: TowerConfig):
            super().__init__()
            self.cfg = cfg
            self.patch = PatchEmbed(cfg.img_size, cfg.patch_size, cfg.embed_dim)
            self.cls = nn.Parameter(torch.zeros(1, 1, cfg.embed_dim))
            self.pos = nn.Parameter(
                torch.zeros(1, self.patch.num_patches + 1, cfg.embed_dim)
            )
            dpr = [cfg.drop_path * i / max(cfg.depth - 1, 1) for i in range(cfg.depth)]
            self.blocks = nn.ModuleList(
                [
                    Block(cfg.embed_dim, cfg.num_heads, cfg.mlp_ratio, dpr[i])
                    for i in range(cfg.depth)
                ]
            )
            self.norm = nn.LayerNorm(cfg.embed_dim)
            self.fusion = MultiScaleFusion(cfg.embed_dim)
            self.subject_head = nn.Linear(cfg.embed_dim, cfg.embed_dim)
            self.scene_head = nn.Linear(cfg.embed_dim, cfg.embed_dim)
            self.text_proj = nn.Linear(cfg.embed_dim, cfg.embed_dim)

        def forward(self, x):
            # x: B,3,H,W
            x = self.patch(x)
            cls = self.cls.expand(x.size(0), -1, -1)
            x = torch.cat([cls, x], dim=1) + self.pos[:, : x.size(1) + 1]
            for blk in self.blocks:
                x = blk(x)
            x = self.norm(x)
            cls_tok = x[:, 0]
            patch_mean = x[:, 1:].mean(dim=1)
            fused = self.fusion(cls_tok, patch_mean)
            return {
                "subject": self.subject_head(fused),
                "scene": self.scene_head(patch_mean),
                "text_slot": self.text_proj(cls_tok),
                "cls": cls_tok,
            }

    def build_tower(variant: str = "M") -> "VToolVisionTransformer":
        key = variant.upper().replace("VTOOL-VL-", "").replace("VL-", "")
        if key not in CONFIGS:
            key = "M"
        return VToolVisionTransformer(CONFIGS[key])

    def parameter_count(model: nn.Module) -> int:
        return sum(p.numel() for p in model.parameters())

else:
    # Stubs when torch missing

    def build_tower(variant: str = "M") -> Any:
        raise RuntimeError("PyTorch not installed — pip install torch (optional)")

    def parameter_count(model: Any) -> int:
        return 0


def describe_architecture(variant: str = "M") -> Dict[str, Any]:
    key = variant.upper().replace("VTOOL-VL-", "").replace("VL-", "")
    cfg = CONFIGS.get(key, CONFIGS["M"])
    return {
        "name": cfg.name,
        "params_b_catalog": cfg.params_b,
        "embed_dim": cfg.embed_dim,
        "depth": cfg.depth,
        "num_heads": cfg.num_heads,
        "mlp_ratio": cfg.mlp_ratio,
        "patch_size": cfg.patch_size,
        "img_size": cfg.img_size,
        "has_torch": HAS_TORCH,
        "weights": "not auto-downloaded; load state_dict manually",
        "heads": ["subject", "scene", "text_slot"],
        "privacy": {"facial_recognition": False, "person_identification": False},
    }
