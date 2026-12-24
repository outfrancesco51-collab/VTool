"""
vtool-VL family — S 3B · M 8B · XL 32B · XXL 70B (6.5.1.0)

Catalog + routing only. Multi-GB weights are NEVER auto-downloaded.
User supplies local paths via VTOOL_VL_*_WEIGHTS when available.

Alongside ensemble RL + dual-stack ML — not a replacement.
No facial recognition / person identification.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass(frozen=True)
class VLVariant:
    id: str
    short: str
    display_name: str
    params_b: float
    vram_gb_min: float
    vram_gb_recommend: float
    max_context: int
    quant_presets: tuple
    strengths: tuple
    notes: str
    weight_env: str = "VTOOL_VL_WEIGHTS"
    vision_tower: str = "subject-scene-object"
    text_tower: str = "query-entity-intent"
    pytorch_arch: str = "VToolVisionTransformer"

    def as_dict(self) -> Dict:
        return {
            "id": self.id,
            "short": self.short,
            "display_name": self.display_name,
            "params_b": self.params_b,
            "vram_gb_min": self.vram_gb_min,
            "vram_gb_recommend": self.vram_gb_recommend,
            "max_context": self.max_context,
            "quant_presets": list(self.quant_presets),
            "strengths": list(self.strengths),
            "notes": self.notes,
            "weight_env": self.weight_env,
            "vision_tower": self.vision_tower,
            "text_tower": self.text_tower,
            "pytorch_arch": self.pytorch_arch,
            "privacy": {
                "facial_recognition": False,
                "person_identification": False,
            },
        }


VL_S = VLVariant(
    id="vtool-VL-S",
    short="S",
    display_name="VTool VL Small (3B)",
    params_b=3.0,
    vram_gb_min=3.5,
    vram_gb_recommend=6.0,
    max_context=8192,
    quant_presets=("Q4_K_M", "Q5_K_M", "Q8_0"),
    strengths=("edge", "raspberry-pi", "low-latency", "subject-tags"),
    notes="3B-class edge tower. Fast subject+scene tags.",
    weight_env="VTOOL_VL_S_WEIGHTS",
    pytorch_arch="VToolVisionTransformerS",
)

VL_M = VLVariant(
    id="vtool-VL-M",
    short="M",
    display_name="VTool VL Medium (8B)",
    params_b=8.0,
    vram_gb_min=7.0,
    vram_gb_recommend=12.0,
    max_context=32768,
    quant_presets=("Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"),
    strengths=("desktop", "balanced", "ocr", "multi-cue-rank"),
    notes="8B-class default desktop vision+text tower.",
    weight_env="VTOOL_VL_M_WEIGHTS",
    pytorch_arch="VToolVisionTransformerM",
)

VL_XL = VLVariant(
    id="vtool-VL-XL",
    short="XL",
    display_name="VTool VL Extra Large (32B)",
    params_b=32.0,
    vram_gb_min=18.0,
    vram_gb_recommend=24.0,
    max_context=131072,
    quant_presets=("Q3_K_M", "Q4_K_M", "Q5_K_M", "Q6_K"),
    strengths=("workstation", "long-video", "deep-scene", "mega-rank"),
    notes="32B-class workstation. Local weights only; never auto-downloaded.",
    weight_env="VTOOL_VL_XL_WEIGHTS",
    pytorch_arch="VToolVisionTransformerXL",
)

VL_XXL = VLVariant(
    id="vtool-VL-XXL",
    short="XXL",
    display_name="VTool VL XXL (70B)",
    params_b=70.0,
    vram_gb_min=40.0,
    vram_gb_recommend=80.0,
    max_context=131072,
    quant_presets=("Q2_K", "Q3_K_M", "Q4_K_M"),
    strengths=("datacenter", "max-quality", "long-context", "research"),
    notes=(
        "70B-class research/datacenter catalog entry. "
        "Requires user-supplied weights (multi-GPU / offload). "
        "VTool never auto-downloads."
    ),
    weight_env="VTOOL_VL_XXL_WEIGHTS",
    pytorch_arch="VToolVisionTransformerXXL",
)

_ALL = (VL_S, VL_M, VL_XL, VL_XXL)

VL_CATALOG: Dict[str, VLVariant] = {}
for _v in _ALL:
    VL_CATALOG[_v.id] = _v
    VL_CATALOG[_v.short] = _v
VL_CATALOG.update(
    {
        "small": VL_S,
        "medium": VL_M,
        "xl": VL_XL,
        "xxl": VL_XXL,
        "3b": VL_S,
        "8b": VL_M,
        "32b": VL_XL,
        "70b": VL_XXL,
        "default": VL_M,
    }
)


def get_vl_variant(name: Optional[str] = None) -> VLVariant:
    if not name:
        import os

        name = os.environ.get("VTOOL_VL_VARIANT", "M")
    key = str(name).strip()
    if key in VL_CATALOG:
        return VL_CATALOG[key]
    low = key.lower()
    for k, v in VL_CATALOG.items():
        if k.lower() == low or v.id.lower() == low:
            return v
    return VL_M


def list_vl_variants() -> List[Dict]:
    seen = set()
    out: List[Dict] = []
    for v in _ALL:
        if v.id in seen:
            continue
        seen.add(v.id)
        out.append(v.as_dict())
    return out
