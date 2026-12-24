"""VTool model catalog — VL variants and text/vision separation (6.5.1.0)."""

from .vl_variants import (
    VLVariant,
    VL_S,
    VL_M,
    VL_XL,
    VL_XXL,
    VL_CATALOG,
    get_vl_variant,
    list_vl_variants,
)
from .text_model import TextSearchModel
from .vision_model import VisionSearchModel
from .pytorch_vision import describe_architecture, HAS_TORCH

__all__ = [
    "VLVariant",
    "VL_S",
    "VL_M",
    "VL_XL",
    "VL_XXL",
    "VL_CATALOG",
    "get_vl_variant",
    "list_vl_variants",
    "TextSearchModel",
    "VisionSearchModel",
    "describe_architecture",
    "HAS_TORCH",
]
