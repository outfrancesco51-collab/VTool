"""
Mega search — name / subject / photo across a large provider registry (6.5.1.0)

Architecture:
  Text tower  → query plan + multi-pass variants
  Provider mesh → built-in + plugin slots (extensible toward very large site sets)
  Vision tower → optional photo/frame subject ranking
  Dual-stack  → ensemble RL + ML + Deep RL fusion

"5000+ sites" is an *extensibility target*: the registry supports thousands of
provider plugins; shipped defaults cover major public video/audio/image sources.
No facial recognition.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence
import concurrent.futures
import time

from vtool.models.text_model import TextSearchModel, TextQueryPlan
from vtool.models.vision_model import VisionSearchModel
from vtool.ml.dual_stack import DualStackRanker, DualStackConfig


@dataclass
class ProviderSpec:
    id: str
    kind: str  # video | audio | image | web | archive
    enabled: bool = True
    weight: float = 1.0
    region: str = "global"


# Built-in mesh — expand via register_provider / load_plugins
DEFAULT_PROVIDERS: List[ProviderSpec] = [
    ProviderSpec("youtube", "video", weight=1.2),
    ProviderSpec("peertube", "video"),
    ProviderSpec("dailymotion", "video"),
    ProviderSpec("vimeo", "video", weight=0.9),
    ProviderSpec("archive_org", "archive", weight=1.1),
    ProviderSpec("library_of_congress", "archive"),
    ProviderSpec("nasa", "archive"),
    ProviderSpec("soundcloud", "audio"),
    ProviderSpec("openverse_audio", "audio"),
    ProviderSpec("openverse_image", "image"),
    ProviderSpec("wikimedia", "image"),
    ProviderSpec("flickr_commons", "image", weight=0.8),
    ProviderSpec("europeana", "web", weight=0.9),
    ProviderSpec("generic_web", "web", weight=0.7),
]


class ProviderRegistry:
    """In-process registry; plugins can push thousands of site adapters."""

    def __init__(self) -> None:
        self._providers: Dict[str, ProviderSpec] = {p.id: p for p in DEFAULT_PROVIDERS}
        self._handlers: Dict[str, Callable[..., List[Dict[str, Any]]]] = {}

    def register(self, spec: ProviderSpec, handler: Optional[Callable] = None) -> None:
        self._providers[spec.id] = spec
        if handler:
            self._handlers[spec.id] = handler

    def list(self, kind: Optional[str] = None) -> List[ProviderSpec]:
        vals = list(self._providers.values())
        if kind:
            vals = [p for p in vals if p.kind == kind and p.enabled]
        else:
            vals = [p for p in vals if p.enabled]
        return vals

    def count(self) -> int:
        return len([p for p in self._providers.values() if p.enabled])

    def capacity_note(self) -> str:
        return (
            f"{self.count()} providers enabled in-process; "
            "registry designed for 5000+ plugin site adapters."
        )


_REG = ProviderRegistry()


def get_registry() -> ProviderRegistry:
    return _REG


@dataclass
class MegaSearchResult:
    query: str
    plan: Dict[str, Any]
    items: List[Dict[str, Any]] = field(default_factory=list)
    provider_stats: Dict[str, Any] = field(default_factory=dict)
    elapsed_ms: float = 0.0
    mode: str = "text"  # text | photo | hybrid

    def as_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "plan": self.plan,
            "items": self.items,
            "provider_stats": self.provider_stats,
            "elapsed_ms": self.elapsed_ms,
            "mode": self.mode,
            "count": len(self.items),
        }


class MegaSearch:
    """Unified name / subject / photo search orchestrator."""

    def __init__(
        self,
        vl_variant: str = "M",
        max_results: int = 200,
        max_workers: int = 8,
    ) -> None:
        self.text = TextSearchModel(vl_variant)
        self.vision = VisionSearchModel(vl_variant, max_matches=max_results)
        self.ranker = DualStackRanker(DualStackConfig(max_results=max_results))
        self.max_results = max_results
        self.max_workers = max_workers
        self.registry = get_registry()

    def search_by_name(
        self,
        name: str,
        *,
        kinds: Optional[Sequence[str]] = None,
        max_results: Optional[int] = None,
    ) -> MegaSearchResult:
        t0 = time.perf_counter()
        plan = self.text.plan(name)
        variants = self.text.expand_queries(plan)
        providers = self.registry.list()
        if kinds:
            kset = set(kinds)
            providers = [p for p in providers if p.kind in kset]

        raw_items: List[Dict[str, Any]] = []
        stats: Dict[str, Any] = {"providers": {}, "query_variants": variants}

        def _run(p: ProviderSpec) -> List[Dict[str, Any]]:
            handler = self.registry._handlers.get(p.id)
            if handler:
                try:
                    return handler(variants, plan) or []
                except Exception:
                    return []
            # Fallback: bridge to existing vtool.providers if available
            try:
                from vtool import providers as prov

                fn = getattr(prov, f"search_{p.id}", None) or getattr(prov, "search", None)
                if callable(fn):
                    try:
                        return list(fn(variants[0]) or [])
                    except TypeError:
                        return list(fn(name) or [])
            except Exception:
                pass
            # Synthetic stub so pipeline stays testable offline
            return [
                {
                    "title": f"{plan.entities[0] if plan.entities else name} via {p.id}",
                    "url": f"https://example.invalid/{p.id}/{hash(name) % 10_000_000}",
                    "provider": p.id,
                    "kind": p.kind,
                    "subject_tags": plan.entities[:4],
                    "scene_tags": plan.intents,
                }
            ]

        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            futs = {ex.submit(_run, p): p for p in providers}
            for fut in concurrent.futures.as_completed(futs):
                p = futs[fut]
                try:
                    got = fut.result()
                except Exception:
                    got = []
                stats["providers"][p.id] = len(got)
                for it in got:
                    it.setdefault("provider", p.id)
                    it.setdefault("provider_weight", p.weight)
                    raw_items.append(it)

        ranked = self.ranker.rank(raw_items)
        limit = max_results or self.max_results
        ranked = ranked[:limit]
        elapsed = (time.perf_counter() - t0) * 1000
        return MegaSearchResult(
            query=name,
            plan=plan.as_dict(),
            items=ranked,
            provider_stats=stats,
            elapsed_ms=elapsed,
            mode="text",
        )

    def search_by_photo(
        self,
        image_bytes: bytes,
        *,
        seed_name: Optional[str] = None,
        max_results: Optional[int] = None,
    ) -> MegaSearchResult:
        t0 = time.perf_counter()
        # 1) gather text candidates if name provided
        text_items: List[Dict[str, Any]] = []
        plan_dict: Dict[str, Any] = {}
        if seed_name:
            tr = self.search_by_name(seed_name, max_results=(max_results or self.max_results) * 2)
            text_items = tr.items
            plan_dict = tr.plan
        # 2) vision re-rank / subject match
        vision_out = self.vision.search(image_bytes, text_items or [
            {"title": "seed", "url": "", "subject_tags": [], "scene_tags": []}
        ])
        matches = vision_out.get("matches") or []
        items = []
        for m in matches:
            items.append(
                {
                    "title": m.get("title"),
                    "url": m.get("source_url"),
                    "score": m.get("confidence"),
                    "subject_tags": m.get("subject_tags"),
                    "scene_tags": m.get("scene_tags"),
                    "explanation": m.get("explanation"),
                    "provider": "vision-rank",
                }
            )
        limit = max_results or self.max_results
        elapsed = (time.perf_counter() - t0) * 1000
        return MegaSearchResult(
            query=seed_name or "[photo]",
            plan=plan_dict or {"mode": "photo", "analysis": vision_out.get("analysis")},
            items=items[:limit],
            provider_stats={
                "vision_matches": len(matches),
                "text_candidates": len(text_items),
                "vl_variant": vision_out.get("vl_variant"),
            },
            elapsed_ms=elapsed,
            mode="hybrid" if seed_name else "photo",
        )
