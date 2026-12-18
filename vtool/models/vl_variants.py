"""
vtool-VL family — three Machine Learning + Vision variants (6.5.1.0)

S  = small / edge (Pi, 4–8 GB)
M  = medium / desktop (8–16 GB)
XL = extra-large / workstation (24 GB+ class weights *catalog*
     — weights are NEVER auto-downloaded; user supplies paths)

These sit *alongside* ensemble RL + dual-stack ML, not instead of them.
No facial recognition / person identification.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass(frozen=True)
class VLVariant:
    id: str
    short: str
    display_name: str
    params_b: float  # nominal parameter scale (billions) — catalog metadata
    vram_gb_min: float
    vram_gb_recommend: float
    max_context: int
    quant_presets: tuple
    strengths: tuple
    notes: str
    # Optional local weight path env keys (never auto-download)
    weight_env: str = "VTOOL_VL_WEIGHTS"
    vision_tower: str = "subject-scene-object"
    text_tower: str = "query-entity-intent"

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
            "privacy": {
                "facial_recognition": False,
                "person_identification": False,
            },
        }


VL_S = VLVariant(
    id="vtool-VL-S",
    short="S",
    display_name="VTool VL Small",
    params_b=3.0,
    vram_gb_min=3.5,
    vram_gb_recommend=6.0,
    max_context=8192,
    quant_presets=("Q4_K_M", "Q5_K_M", "Q8_0"),
    strengths=("edge", "raspberry-pi", "low-latency", "subject-tags"),
    notes="Edge / Pi friendly. Fast subject+scene tags; pairs with dual-stack RL.",
    weight_env="VTOOL_VL_S_WEIGHTS",
)

VL_M = VLVariant(
    id="vtool-VL-M",
    short="M",
    display_name="VTool VL Medium",
    params_b=8.0,
    vram_gb_min=7.0,
    vram_gb_recommend=12.0,
    max_context=32768,
    quant_presets=("Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"),
    strengths=("desktop", "balanced", "ocr", "multi-cue-rank"),
    notes="Default desktop vision+text tower. Strong multi-cue ranking.",
    weight_env="VTOOL_VL_M_WEIGHTS",
)

VL_XL = VLVariant(
    id="vtool-VL-XL",
    short="XL",
    display_name="VTool VL Extra Large",
    params_b=32.0,
    vram_gb_min=18.0,
    vram_gb_recommend=24.0,
    max_context=131072,
    quant_presets=("Q3_K_M", "Q4_K_M", "Q5_K_M", "Q6_K"),
    strengths=("workstation", "long-video", "deep-scene", "mega-rank"),
    notes=(
        "Catalog entry for huge local weights. User must supply paths via env; "
        "VTool never auto-downloads multi-GB weights."
    ),
    weight_env="VTOOL_VL_XL_WEIGHTS",
)

VL_CATALOG: Dict[str, VLVariant] = {
    VL_S.id: VL_S,
    VL_S.short: VL_S,
    VL_M.id: VL_M,
    VL_M.short: VL_M,
    VL_XL.id: VL_XL,
    VL_XL.short: VL_XL,
    "small": VL_S,
    "medium": VL_M,
    "xl": VL_XL,
    "default": VL_M,
}


def get_vl_variant(name: Optional[str] = None) -> VLVariant:
    if not name:
        import os

        name = os.environ.get("VTOOL_VL_VARIANT", "M")
    key = str(name).strip()
    if key in VL_CATALOG:
        return VL_CATALOG[key]
    # fuzzy
    low = key.lower()
    for k, v in VL_CATALOG.items():
        if k.lower() == low or v.id.lower() == low:
            return v
    return VL_M


def list_vl_variants() -> List[Dict]:
    seen = set()
    out: List[Dict] = []
    for v in (VL_S, VL_M, VL_XL):
        if v.id in seen:
            continue
        seen.add(v.id)
        out.append(v.as_dict())
    return out
