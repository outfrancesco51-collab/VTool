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


# ----------------------------------------------------------------------
# 6.5.1.0 extended search: weighted query expansion, provider fan-out
# budget allocation, explainable MMR rerank with dedup + provider cap.
# Pure functions over plain dicts (the /api/search payload shape), so
# they are offline-testable and reusable from CLI/API/Vue UI.
# ----------------------------------------------------------------------

def expand_query_variants(query: str, max_variants: int = 12) -> list[dict]:
    """Weighted variants: exact, quoted, intitle, synonym/translation
    expansions from query.analyze_query, intent suffixes, negatives.

    Each variant: {text, weight, kind}. Weights decay by kind so a
    fan-out search can spend its budget where precision is highest.
    """
    core = re.sub(r"\s+", " ", query or "").strip()
    if not core:
        return []
    intent = detect_intent(core)
    variants: list[dict] = [
        {"text": core, "weight": 1.0, "kind": "exact"},
        {"text": f'"{core}"', "weight": 0.82, "kind": "phrase"},
        {"text": f"intitle:{core}", "weight": 0.74, "kind": "intitle"},
    ]
    try:
        from .query import analyze_query
        analysis = analyze_query(core, max_variants=max_variants)
        for v in getattr(analysis, "variants", []) or []:
            text = getattr(v, "text", None) or (
                v.get("text") if isinstance(v, dict) else None)
            weight = getattr(v, "weight", None) or (
                v.get("weight") if isinstance(v, dict) else None)
            if text and text.lower() != core.lower():
                variants.append({"text": str(text),
                                 "weight": round(float(weight or 0.6), 3),
                                 "kind": "expansion"})
    except Exception:
        pass  # expansion is best-effort; exact/phrase/intitle remain
    suffix = {"game": "gameplay", "audio": "official audio",
              "image": "high resolution", "code": "tutorial",
              "frame": "scene"}.get(intent)
    if suffix and suffix not in core.lower():
        variants.append({"text": f"{core} {suffix}", "weight": 0.66,
                         "kind": "intent"})
    seen, out = set(), []
    for v in sorted(variants, key=lambda x: -x["weight"]):
        key = v["text"].lower()
        if key not in seen:
            seen.add(key)
            out.append(v)
    return out[:max(1, int(max_variants))]


def provider_fanout(query: str, providers: list[str] | None = None,
                    budget: int = 96) -> list[dict]:
    """Allocate a result budget across providers by intent + weight.

    Returns [{name, weight, limit}] with limits summing to ~budget
    (largest-remainder rounding), heaviest provider first.
    """
    plan = search_plan(query, providers)
    chosen = plan["providers"] or [{"name": "youtube", "weight": 1.0}]
    total_w = sum(p["weight"] for p in chosen) or 1.0
    budget = max(len(chosen), int(budget))
    raw = [(p["name"], p["weight"], budget * p["weight"] / total_w)
           for p in chosen]
    limits = {name: max(2, int(value)) for name, _, value in raw}
    # Largest-remainder fix-up toward the requested budget.
    order = sorted(raw, key=lambda x: -(x[2] - int(x[2])))
    i = 0
    while sum(limits.values()) < budget and order:
        limits[order[i % len(order)][0]] += 1
        i += 1
    return [{"name": name, "weight": weight, "limit": limits[name]}
            for name, weight, _ in sorted(raw, key=lambda x: -x[1])]


def extended_search_plan(query: str, providers: list[str] | None = None,
                         budget: int = 96,
                         max_variants: int = 12) -> dict:
    """Full explainable plan surfaced by /api/search and the Vue UI."""
    base = search_plan(query, providers)
    return {
        **base,
        "variants_weighted": expand_query_variants(query, max_variants),
        "fanout": provider_fanout(query, providers, budget),
        "budget": int(budget),
        "rerank": ("dedup canonical-URL + fuzzy title, MMR diversity "
                   "(lambda=0.72), soft provider cap, score explain"),
    }


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9à-ÿ]{2,}", (text or "").lower()))


def _title_similarity(a: dict, b: dict) -> float:
    ta, tb = _tokens(a.get("title", "")), _tokens(b.get("title", ""))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def rerank_results(results: list[dict], query: str, lam: float = 0.72,
                   provider_cap_ratio: float = 0.55,
                   limit: int | None = None) -> tuple[list[dict], dict]:
    """MMR rerank over payload dicts with dedup + soft provider cap.

    Relevance blends the engine score with query/title overlap so a
    high-score off-topic item cannot bury an exact match; MMR then
    penalises near-duplicate titles/channels for diversity. Every
    kept item gains ``rerank`` explain fields. Returns (items, meta).
    """
    items = [dict(r) for r in (results or []) if isinstance(r, dict)]
    q_tokens = _tokens(query)
    # Dedup: canonical URL first, then fuzzy title >= 0.92.
    deduped, seen_urls, dropped = [], set(), 0
    for item in items:
        key = canonical_url(str(item.get("url", "")))
        if key and key in seen_urls:
            dropped += 1
            continue
        if any(_title_similarity(item, kept) >= 0.92
               and str(item.get("channel", "")).lower()
               == str(kept.get("channel", "")).lower()
               for kept in deduped):
            dropped += 1
            continue
        if key:
            seen_urls.add(key)
        deduped.append(item)
    for item in deduped:
        title_tokens = _tokens(item.get("title", ""))
        overlap = (len(q_tokens & title_tokens) / len(q_tokens)
                   if q_tokens else 0.0)
        try:
            score = float(item.get("score") or 0.0)
        except (TypeError, ValueError):
            score = 0.0
        item["_relevance"] = round(0.78 * max(0.0, min(1.0, score))
                                   + 0.22 * overlap, 6)
        item["_overlap"] = round(overlap, 4)
    cap = max(2, int(round((limit or len(deduped) or 1)
                           * provider_cap_ratio)))
    selected: list[dict] = []
    pool = list(deduped)
    provider_counts: dict[str, int] = {}
    while pool and (limit is None or len(selected) < limit):
        best, best_value, best_sim = None, None, 0.0
        for item in pool:
            sim = max((_title_similarity(item, s) for s in selected),
                      default=0.0)
            same_channel = any(
                str(item.get("channel", "")).lower()
                == str(s.get("channel", "")).lower() and item.get("channel")
                for s in selected)
            diversity_penalty = max(sim, 0.35 if same_channel else 0.0)
            value = lam * item["_relevance"] \
                - (1.0 - lam) * diversity_penalty
            provider = str(item.get("platform")
                           or item.get("provider") or "web")
            if provider_counts.get(provider, 0) >= cap and len(pool) > 1:
                value -= 0.08  # soft cap: demote, never hide outright
            if best_value is None or value > best_value:
                best, best_value, best_sim = item, value, sim
        pool.remove(best)
        provider = str(best.get("platform") or best.get("provider")
                       or "web")
        provider_counts[provider] = provider_counts.get(provider, 0) + 1
        best["rerank"] = {
            "relevance": best.pop("_relevance"),
            "query_overlap": best.pop("_overlap"),
            "mmr_value": round(best_value, 6),
            "max_title_similarity": round(best_sim, 4),
            "provider_rank": provider_counts[provider],
        }
        selected.append(best)
    for item in pool:  # leftovers beyond limit keep no private keys
        item.pop("_relevance", None)
        item.pop("_overlap", None)
    meta = {"input": len(items), "kept": len(selected),
            "duplicates_dropped": dropped, "lambda": lam,
            "provider_cap": cap, "providers": provider_counts,
            "method": "MMR + canonical/fuzzy dedup + soft provider cap"}
    return selected, meta
