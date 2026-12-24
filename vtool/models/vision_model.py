"""
Vision search model tower — subject / scene / photo pipeline (6.5.1.0)

Separate from text tower. Uses vtool-vision-1 + VL variant metadata.
Never performs facial recognition or person identification.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from vtool.vision.vtool_vision_1 import VToolVision1, VisionSearchConfig


class VisionSearchModel:
    MODEL_KIND = "vision"

    def __init__(self, vl_variant: str = "M", max_matches: int = 200) -> None:
        from .vl_variants import get_vl_variant

        self.variant = get_vl_variant(vl_variant)
        self.max_matches = min(500, max(1, max_matches))
        self._engine = VToolVision1(
            VisionSearchConfig(
                max_matches=self.max_matches,
                use_ml_ranker=True,
                use_deep_rl=True,
                allow_face_identification=False,
            )
        )

    def analyze(self, image_bytes: bytes, meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        out = self._engine.analyze_frame(image_bytes, meta)
        out["vl_variant"] = self.variant.as_dict()
        return out

    def search(
        self,
        image_bytes: bytes,
        candidates: Sequence[Dict[str, Any]],
        meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        out = self._engine.search(image_bytes, candidates, meta)
        out["vl_variant"] = self.variant.id
        return out
