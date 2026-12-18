"""
Fast search facade — 6.5.1.0 refactor entrypoint.

Keeps legacy modules (core, providers, scoring, ensemble_rl, …) intact and
routes new calls through MegaSearch + dual-stack + VL variants.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from vtool.search_mega import MegaSearch, get_registry
from vtool.models.vl_variants import list_vl_variants, get_vl_variant


class SearchEngine:
    def __init__(self, vl_variant: str = "M", max_results: int = 200) -> None:
        self.vl_variant = vl_variant
        self.max_results = max_results
        self._mega = MegaSearch(vl_variant=vl_variant, max_results=max_results)

    def by_name(self, name: str, **kw: Any) -> Dict[str, Any]:
        return self._mega.search_by_name(name, **kw).as_dict()

    def by_photo(self, image_bytes: bytes, seed_name: Optional[str] = None, **kw: Any) -> Dict[str, Any]:
        return self._mega.search_by_photo(image_bytes, seed_name=seed_name, **kw).as_dict()

    def catalog(self) -> Dict[str, Any]:
        reg = get_registry()
        return {
            "vl_variants": list_vl_variants(),
            "active_vl": get_vl_variant(self.vl_variant).as_dict(),
            "providers_enabled": reg.count(),
            "provider_capacity": reg.capacity_note(),
            "max_results": self.max_results,
            "privacy": {
                "facial_recognition": False,
                "person_identification": False,
            },
        }


def quick_name_search(name: str, vl: str = "M", max_results: int = 200) -> Dict[str, Any]:
    return SearchEngine(vl, max_results).by_name(name)
