"""Vision package: keep the historical vtool/vision.py API and the new towers.

Python prefers the package over vtool/vision.py, so this module loads the
legacy file explicitly and re-exports it (analyze_thumbnail, query_relevance,
_nms, describe_scene, available, ...).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

_LEGACY = Path(__file__).resolve().parent.parent / "vision.py"
_spec = importlib.util.spec_from_file_location("vtool._vision_legacy", _LEGACY)
if _spec is None or _spec.loader is None:
    raise ImportError(f"cannot load legacy vision module from {_LEGACY}")
_legacy = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_legacy)

for _name in dir(_legacy):
    if _name.startswith("__"):
        continue
    globals()[_name] = getattr(_legacy, _name)

from .vtool_vision_1 import VToolVision1, VisionMatch, VisionSearchConfig

__all__ = [n for n in globals() if not n.startswith("_") or n == "_nms"]
__all__ += ["VToolVision1", "VisionMatch", "VisionSearchConfig"]
