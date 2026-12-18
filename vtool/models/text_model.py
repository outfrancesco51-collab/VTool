"""
Text search model tower — entity / name / intent understanding (6.5.1.0)

Separate from the vision tower. Used for "search by name", channel,
keywords, and subject labels. Feeds provider fan-out + dual-stack ranker.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence
import re


@dataclass
class TextQueryPlan:
    raw: str
    normalized: str
    entities: List[str] = field(default_factory=list)
    intents: List[str] = field(default_factory=list)
    languages: List[str] = field(default_factory=list)
    positive_terms: List[str] = field(default_factory=list)
    negative_terms: List[str] = field(default_factory=list)
    exact_phrases: List[str] = field(default_factory=list)
    provider_hints: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "raw": self.raw,
            "normalized": self.normalized,
            "entities": self.entities,
            "intents": self.intents,
            "languages": self.languages,
            "positive_terms": self.positive_terms,
            "negative_terms": self.negative_terms,
            "exact_phrases": self.exact_phrases,
            "provider_hints": self.provider_hints,
        }


class TextSearchModel:
    """Lightweight + pluggable text tower (no auto weight download)."""

    MODEL_KIND = "text"

    def __init__(self, vl_variant: str = "M") -> None:
        from .vl_variants import get_vl_variant

        self.variant = get_vl_variant(vl_variant)

    def plan(self, query: str) -> TextQueryPlan:
        raw = (query or "").strip()
        norm = re.sub(r"\s+", " ", raw).strip()
        # negatives: -term or -"phrase"
        neg = re.findall(r"-(?:\"([^\"]+)\"|(\S+))", norm)
        negatives = [a or b for a, b in neg if (a or b)]
        cleaned = re.sub(r"-(?:\"[^\"]+\"|\S+)", " ", norm)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        phrases = re.findall(r"\"([^\"]+)\"", cleaned)
        tokens = [t for t in re.split(r"[^\w]+", cleaned, flags=re.UNICODE) if len(t) > 1]

        intents: List[str] = []
        low = cleaned.lower()
        if any(k in low for k in ("video", "clip", "episode", "stream")):
            intents.append("video")
        if any(k in low for k in ("image", "photo", "pic", "frame")):
            intents.append("image")
        if any(k in low for k in ("channel", "canale", "creator")):
            intents.append("channel")
        if any(k in low for k in ("song", "audio", "music", "track")):
            intents.append("audio")
        if not intents:
            intents.append("mixed")

        langs = []
        if re.search(r"[àèéìòù]", low):
            langs.append("it")
        langs.append("en")

        entities = []
        # Capitalized runs as weak entity candidates
        for m in re.finditer(r"\b([A-Z][a-z0-9]+(?:\s+[A-Z][a-z0-9]+)*)\b", raw):
            entities.append(m.group(1))
        if not entities and tokens:
            entities = tokens[:3]

        hints = []
        if "video" in intents:
            hints.extend(["youtube", "peertube", "dailymotion", "archive"])
        if "audio" in intents:
            hints.extend(["soundcloud", "openverse"])
        if "image" in intents:
            hints.extend(["wikimedia", "openverse"])

        return TextQueryPlan(
            raw=raw,
            normalized=cleaned,
            entities=entities[:12],
            intents=intents,
            languages=langs,
            positive_terms=tokens[:32],
            negative_terms=negatives,
            exact_phrases=phrases,
            provider_hints=list(dict.fromkeys(hints)),
        )

    def expand_queries(self, plan: TextQueryPlan) -> List[str]:
        """Generate multi-pass query variants for provider fan-out."""
        out: List[str] = []
        if plan.normalized:
            out.append(plan.normalized)
        for ph in plan.exact_phrases:
            out.append(f'"{ph}"')
        if plan.entities:
            out.append(" ".join(plan.entities[:4]))
            out.append(f'intitle:{plan.entities[0]}')
        # IT/EN light synonym hooks
        syn = {
            "video": ["clip", "filmato"],
            "canale": ["channel"],
            "foto": ["photo", "image"],
        }
        low = plan.normalized.lower()
        for k, vals in syn.items():
            if k in low:
                for v in vals:
                    out.append(plan.normalized.replace(k, v))
        # dedupe
        seen = set()
        uniq: List[str] = []
        for q in out:
            q2 = q.strip()
            if q2 and q2 not in seen:
                seen.add(q2)
                uniq.append(q2)
        return uniq[:24]
