"""VTool — intelligent multi-site video/image search with dual-stack AI.

Public surface (6.5.1.0)
------------------------
::

    import vtool
    from vtool import SearchEngine, list_vl_variants, MegaSearch
    from vtool.models import VL_S, VL_M, VL_XL, TextSearchModel, VisionSearchModel

Provider multi-site search, ensemble RL + ML + Deep RL (dual stack),
vtool-vision-1 subject/scene ranking, VL-S/M/XL catalog, local HTTP API v3.
Vision: objects, scene, face *presence* only — never facial recognition.
"""

from vtool.version import __version__  # single source of truth

__all__ = [
    "__version__",
    "SearchEngine",
    "MegaSearch",
    "list_vl_variants",
    "get_vl_variant",
]


def __getattr__(name: str):
    if name == "SearchEngine":
        from vtool.search_engine import SearchEngine

        return SearchEngine
    if name == "MegaSearch":
        from vtool.search_mega import MegaSearch

        return MegaSearch
    if name == "list_vl_variants":
        from vtool.models import list_vl_variants

        return list_vl_variants
    if name == "get_vl_variant":
        from vtool.models import get_vl_variant

        return get_vl_variant
    raise AttributeError(name)
