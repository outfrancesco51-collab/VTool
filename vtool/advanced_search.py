"""Advanced federated search planning (v6.5).

Builds on query.py: intent routing (video / image / code / game / frame),
provider fan-out plan with per-provider weights, exact-phrase and
intitle variants, negative terms, and reciprocal-rank fusion of result
lists with deduplication by canonical URL. Pure functions, offline.
"""
from __future__ import annotations

import re
from urllib.parse import urlparse, parse_qsl, urlencode

INTENT_SIGNALS = {
    "code": ("codice", "code", "script", "python", "github", "tutorial "
             "programmazione"),
    "game": ("gioco", "game", "mod", "gameplay", "speedrun", "ets2",
             "fivem"),
    "frame": ("frame", "screenshot", "questa scena", "che video è"),
    "image": ("immagine", "foto", "image", "wallpaper", "poster"),
    "audio": ("canzone", "song", "audio", "soundtrack", "ost"),
}

PROVIDER_WEIGHTS = {"youtube": 1.0, "dailymotion": 0.8, "archive": 0.75,
                    "commons": 0.7, "soundcloud": 0.7, "peertube": 0.65,
                    "loc": 0.6, "nasa": 0.55, "openverse": 0.65,
                    "europeana": 0.6}


def detect_intent(query: str) -> str:
    q = f" {query.lower()} "
    best, score = "video", 0
    for intent, signals in INTENT_SIGNALS.items():
        hits = sum(1 for s in signals if s in q)
        if hits > score:
            best, score = intent, hits
    return best


def canonical_url(url: str) -> str:
    try:
        p = urlparse(url.strip())
    except ValueError:
        return url.strip().lower()
    host = p.netloc.lower().removeprefix("www.")
    keep = [(k, v) for k, v in parse_qsl(p.query)
            if k in ("v", "id")]
    query = urlencode(sorted(keep))
    return f"{host}{p.path.rstrip('/')}" + (f"?{query}" if query else "")


def fuse_rankings(rankings: list[list[dict]], k: int = 60,
                  limit: int = 30) -> list[dict]:
    """Reciprocal-rank fusion + dedup by canonical URL."""
    scores: dict[str, float] = {}
    items: dict[str, dict] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            key = canonical_url(str(item.get("url", ""))) or \
                str(item.get("title", "")).lower()
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            items.setdefault(key, item)
    ordered = sorted(scores, key=lambda key: -scores[key])[:limit]
    return [{**items[key], "fusion_score": round(scores[key], 6)}
            for key in ordered]


def search_plan(query: str, providers: list[str] | None = None) -> dict:
    intent = detect_intent(query)
    chosen = providers or list(PROVIDER_WEIGHTS)
    if intent == "audio":
        chosen = [p for p in chosen if p in
                  ("soundcloud", "youtube", "archive", "openverse")]
    elif intent == "image":
        chosen = [p for p in chosen if p in
                  ("commons", "openverse", "archive", "europeana",
                   "nasa", "loc")]
    core = re.sub(r"\s+", " ", query).strip()
    variants = [core, f'"{core}"', f"intitle:{core}"]
    negatives = []
    if intent == "game":
        variants.append(f"{core} gameplay")
        negatives = ["-reaction", "-shorts"]
    return {"query": query, "intent": intent,
            "providers": [{"name": p,
                           "weight": PROVIDER_WEIGHTS.get(p, 0.5)}
                          for p in chosen],
            "variants": variants, "negatives": negatives,
            "fusion": "reciprocal-rank (k=60) + canonical-URL dedup"}
