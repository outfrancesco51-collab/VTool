"""Ricerca AI tipo Perplexity, configurabile, con citazioni.

Provider (chiavi solo da env dell'utente, mai hardcoded):
- perplexity: PERPLEXITY_API_KEY, modello sonar configurabile
- tavily: TAVILY_API_KEY
- brave: BRAVE_API_KEY
- searxng: VTOOL_SEARXNG_URL (istanza locale/self-hosted, JSON)
- local: fallback RAG sui risultati VTool + sintesi locale onesta
  (nessuna risposta inventata senza fonti).

Ogni risposta porta fonti numerate [1..n] con URL, come Perplexity.
"""
from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request


def _post_json(url, payload, headers=None, timeout=30):
    req = urllib.request.Request(
        url, method="POST", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"{}")


def _get_json(url, headers=None, timeout=30):
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"{}")


def provider_status() -> dict:
    return {
        "perplexity": bool(os.environ.get("PERPLEXITY_API_KEY")),
        "tavily": bool(os.environ.get("TAVILY_API_KEY")),
        "brave": bool(os.environ.get("BRAVE_API_KEY")),
        "searxng": bool(os.environ.get("VTOOL_SEARXNG_URL")),
        "local_rag": True,
        "preferred": os.environ.get("VTOOL_SEARCH_PROVIDER", "auto"),
        "note": "chiavi solo da variabili ambiente dell'utente"}


def _sources_from_results(results) -> list[dict]:
    out = []
    for r in results or []:
        if isinstance(r, dict):
            title = r.get("title") or r.get("name") or ""
            url = r.get("url") or r.get("link") or ""
            snippet = r.get("snippet") or r.get("description") \
                or r.get("content") or ""
        else:
            title, url, snippet = str(r), "", ""
        if title or url:
            out.append({"title": title, "url": url,
                        "snippet": str(snippet)[:500]})
    return out


def _format_answer(text: str, sources: list[dict]) -> dict:
    cited = "\n".join(f"[{i}] {s['title']} — {s['url']}"
                      for i, s in enumerate(sources, 1))
    return {"ok": True, "answer": text, "sources": sources,
            "citations": cited}


def search_perplexity(query: str, model: str = "") -> dict:
    key = os.environ.get("PERPLEXITY_API_KEY", "")
    if not key:
        return {"ok": False, "error": "PERPLEXITY_API_KEY non impostata"}
    data = _post_json(
        "https://api.perplexity.ai/chat/completions",
        {"model": model or os.environ.get("VTOOL_PERPLEXITY_MODEL",
                                          "sonar"),
         "messages": [{"role": "user", "content": query}]},
        {"Authorization": f"Bearer {key}"})
    text = (data.get("choices") or [{}])[0].get(
        "message", {}).get("content", "")
    sources = [{"title": u, "url": u, "snippet": ""}
               for u in data.get("citations") or []]
    return {"provider": "perplexity", **_format_answer(text, sources)}


def search_tavily(query: str, max_results: int = 8) -> dict:
    key = os.environ.get("TAVILY_API_KEY", "")
    if not key:
        return {"ok": False, "error": "TAVILY_API_KEY non impostata"}
    data = _post_json("https://api.tavily.com/search",
                      {"api_key": key, "query": query,
                       "max_results": max_results,
                       "include_answer": True})
    sources = _sources_from_results(data.get("results"))
    return {"provider": "tavily",
            **_format_answer(data.get("answer") or "", sources)}


def search_brave(query: str, max_results: int = 8) -> dict:
    key = os.environ.get("BRAVE_API_KEY", "")
    if not key:
        return {"ok": False, "error": "BRAVE_API_KEY non impostata"}
    url = "https://api.search.brave.com/res/v1/web/search?" + \
        urllib.parse.urlencode({"q": query, "count": max_results})
    data = _get_json(url, {"X-Subscription-Token": key,
                           "Accept": "application/json"})
    sources = _sources_from_results(
        (data.get("web") or {}).get("results"))
    text = "\n".join(f"[{i}] {s['snippet']}"
                     for i, s in enumerate(sources, 1) if s["snippet"])
    return {"provider": "brave", **_format_answer(text, sources)}


def search_searxng(query: str, max_results: int = 8) -> dict:
    base = os.environ.get("VTOOL_SEARXNG_URL", "").rstrip("/")
    if not base:
        return {"ok": False, "error": "VTOOL_SEARXNG_URL non impostata"}
    url = base + "/search?" + urllib.parse.urlencode(
        {"q": query, "format": "json"})
    data = _get_json(url)
    sources = _sources_from_results(data.get("results"))[:max_results]
    text = "\n".join(f"[{i}] {s['snippet']}"
                     for i, s in enumerate(sources, 1) if s["snippet"])
    return {"provider": "searxng", **_format_answer(text, sources)}


def search_local(query: str, results=None) -> dict:
    """Fallback onesto: RAG locale, nessuna fonte inventata."""
    from .rag_chat import rag_answer
    ans = rag_answer(query, results or [], None)
    sources = _sources_from_results(results)
    text = ans.get("answer") or (
        "Nessun provider di ricerca configurato e nessun risultato "
        "locale: imposta PERPLEXITY_API_KEY / TAVILY_API_KEY / "
        "BRAVE_API_KEY / VTOOL_SEARXNG_URL, oppure cerca prima con "
        "VTool e riprova.")
    return {"provider": "local_rag", **_format_answer(text, sources)}


_PROVIDERS = {"perplexity": search_perplexity, "tavily": search_tavily,
              "brave": search_brave, "searxng": search_searxng}


def ai_search(query: str, provider: str = "", results=None) -> dict:
    """Ricerca AI con citazioni; auto = primo provider configurato."""
    if not str(query).strip():
        return {"ok": False, "error": "query vuota"}
    chosen = provider or os.environ.get("VTOOL_SEARCH_PROVIDER", "auto")
    if chosen == "local":
        return search_local(query, results)
    order = [chosen] if chosen in _PROVIDERS else \
        ["perplexity", "tavily", "brave", "searxng"]
    errors = []
    for name in order:
        try:
            out = _PROVIDERS[name](query)
        except Exception as exc:
            out = {"ok": False,
                   "error": f"{type(exc).__name__}: {exc}"[:200]}
        if out.get("ok"):
            return out
        errors.append(f"{name}: {out.get('error')}")
    fallback = search_local(query, results)
    fallback["provider_errors"] = errors
    return fallback


__all__ = ["provider_status", "ai_search", "search_perplexity",
           "search_tavily", "search_brave", "search_searxng",
           "search_local"]


# ======================================================================
# Ricerca multi-provider offline-first: piano query (expansion/intento),
# routing pesato da feedback (bandit), fusione RRF + dedup/clustering
# delle fonti, ranking BM25F/TF-IDF/embedding con explain, sintesi
# estrattiva citata (mai testo inventato: solo frasi delle fonti).
# Le funzioni provider sopra restano invariate; qui si lavora su
# risultati gia ottenuti, quindi tutto e testabile senza rete/chiavi.
# ======================================================================
import math as _math
import re as _re
import time as _time
from collections import OrderedDict as _OrderedDict

from .scoring import (ProviderWeighter, advanced_rank, canonical_url,
                      cluster_results, detect_intent, expand_query,
                      rrf_fuse, tokenize)

AI_PROVIDERS = ("perplexity", "tavily", "brave", "searxng", "local_rag")

# Prior di routing per intento (dichiarati, poi corretti dal feedback):
# domande -> motori con risposta; news -> brave/tavily; video -> locali.
_INTENT_PRIORS = {
    "question": {"perplexity": 1.3, "tavily": 1.2, "brave": 1.0,
                 "searxng": 0.9, "local_rag": 0.8},
    "news": {"brave": 1.3, "tavily": 1.2, "perplexity": 1.1,
             "searxng": 1.0, "local_rag": 0.6},
    "music": {"local_rag": 1.3, "brave": 1.0, "searxng": 0.9,
              "tavily": 0.8, "perplexity": 0.8},
    "tutorial": {"tavily": 1.2, "perplexity": 1.1, "brave": 1.0,
                 "searxng": 1.0, "local_rag": 0.9},
}
_DEFAULT_PRIOR = {p: 1.0 for p in AI_PROVIDERS}


def plan_search(query: str, vocabulary=None,
                weighter: ProviderWeighter | None = None) -> dict:
    """Piano di ricerca: expansion, varianti per provider, ordine di
    routing (prior intento x pesi bandit da feedback, se forniti)."""
    expansion = expand_query(query, vocabulary=vocabulary)
    intent = expansion["intent"]
    priors = dict(_DEFAULT_PRIOR)
    for key, table in _INTENT_PRIORS.items():
        if intent.get(key):
            for provider, factor in table.items():
                priors[provider] *= factor
    bandit = weighter.weights(list(AI_PROVIDERS)) if weighter else {}
    scores = {p: priors[p] * (0.5 + bandit.get(p, 0.2)) for p in AI_PROVIDERS}
    order = sorted(AI_PROVIDERS, key=lambda p: (-scores[p], p))
    status = provider_status()
    configured = [p for p in order
                  if status.get(p) or p == "local_rag"]
    variants = expansion["variants"]
    per_provider = {}
    for provider in AI_PROVIDERS:
        # Perplexity gradisce la domanda naturale; i motori keyword
        # la variante espansa; SearXNG locale la frase+termini.
        if provider == "perplexity":
            chosen = variants[0]
        elif provider in ("brave", "searxng"):
            chosen = next((v for v in variants if v["kind"] == "sinonimi"),
                          variants[0])
        else:
            chosen = next((v for v in variants if v["kind"] == "corretta"),
                          variants[0])
        per_provider[provider] = {"query": chosen["text"],
                                  "variant_kind": chosen["kind"],
                                  "routing_score": round(scores[provider], 4),
                                  "configured": provider in configured}
    return {"query": query, "intent": intent,
            "expansion": expansion, "provider_order": order,
            "configured_order": configured,
            "per_provider": per_provider}


def normalize_source(raw, provider: str = "", rank: int = 0) -> dict:
    """Fonte uniforme {title,url,snippet,provider,rank,canonical}."""
    if isinstance(raw, dict):
        title = raw.get("title") or raw.get("name") or ""
        url = raw.get("url") or raw.get("link") or ""
        snippet = (raw.get("snippet") or raw.get("description")
                   or raw.get("content") or "")
        provider = provider or str(raw.get("provider")
                                   or raw.get("platform") or "")
    else:
        title, url, snippet = str(raw), "", ""
    return {"title": str(title), "url": str(url),
            "snippet": str(snippet)[:1000], "provider": provider,
            "rank": int(rank), "canonical": canonical_url(str(url))}


def merge_sources(results_by_provider: dict,
                  weighter: ProviderWeighter | None = None) -> list[dict]:
    """Fonde le fonti di piu provider: dedup URL canonica (tiene lo
    snippet piu lungo, accumula provider), punteggio RRF pesato dai
    pesi bandit, ordinamento deterministico."""
    providers = sorted(results_by_provider or {})
    weights = (weighter.weights(providers) if weighter and providers
               else {p: 1.0 for p in providers})
    by_key: dict[str, dict] = {}
    rankings: dict[str, list[str]] = {}
    for provider in providers:
        ranking = []
        for rank, raw in enumerate(results_by_provider[provider] or []):
            src = normalize_source(raw, provider, rank)
            if not src["title"] and not src["url"]:
                continue
            key = src["canonical"] or f"{provider}:{rank}:{src['title']}"
            ranking.append(key)
            existing = by_key.get(key)
            if existing is None:
                src["providers"] = [provider]
                by_key[key] = src
            else:
                if provider not in existing["providers"]:
                    existing["providers"].append(provider)
                if len(src["snippet"]) > len(existing["snippet"]):
                    existing["snippet"] = src["snippet"]
                if not existing["title"]:
                    existing["title"] = src["title"]
                existing["rank"] = min(existing["rank"], rank)
        rankings[provider] = ranking
    fused = dict(rrf_fuse([rankings[p] for p in providers],
                          weights=[weights.get(p, 1.0) * len(providers)
                                   for p in providers]))
    out = []
    for key, src in by_key.items():
        item = dict(src)
        item["rrf_score"] = round(fused.get(key, 0.0), 6)
        item["found_in"] = len(item["providers"])
        out.append(item)
    return sorted(out, key=lambda s: (-s["rrf_score"], -s["found_in"],
                                      s["title"], s["url"]))


def rank_sources(query: str, sources, weighter=None, diversify=0.0,
                 vocabulary=None) -> list[dict]:
    """Ranking ML delle fonti (advanced_rank) con explain per fonte;
    i duplicati near-identici collassano in cluster annotati."""
    docs = []
    for src in sources or []:
        doc = normalize_source(src, str(src.get("provider", ""))
                               if isinstance(src, dict) else "")
        doc["description"] = doc["snippet"]
        doc["platform"] = doc["provider"] or "other"
        doc["channel"] = doc["canonical"].split("/")[0] if doc["canonical"] \
            else ""
        if isinstance(src, dict) and src.get("rrf_score") is not None:
            doc["rrf_score"] = src["rrf_score"]
            doc["found_in"] = src.get("found_in", 1)
            doc["providers"] = src.get("providers", [doc["provider"]])
        docs.append(doc)
    ranked = advanced_rank(docs, query, provider_weighter=weighter,
                           diversify=diversify, vocabulary=vocabulary)
    for doc in ranked:
        # Bonus consenso multi-provider: stessa fonte da piu motori.
        found = int(doc.get("found_in", 1) or 1)
        if found > 1:
            doc["score"] = round(min(1.0, doc["score"]
                                     + 0.02 * (found - 1)), 4)
            doc["score_breakdown"]["consenso_provider"] = found
    return sorted(ranked, key=lambda d: (-d["score"], d["title"], d["url"]))


_SENTENCE_RE = _re.compile(r"[^.!?…]+[.!?…]?")


def extractive_answer(query: str, sources, max_sentences: int = 5) -> dict:
    """Sintesi estrattiva citata: frasi verbatim dagli snippet, scelte
    per copertura query + centralita TF-IDF, con citazione [n].

    Nessuna frase inventata: se gli snippet sono vuoti lo dichiara.
    """
    from .scoring import tfidf_scores
    sources = list(sources or [])
    sentences = []  # (testo, indice_fonte)
    for i, src in enumerate(sources):
        snippet = str(src.get("snippet", "") if isinstance(src, dict)
                      else "")
        for match in _SENTENCE_RE.findall(snippet):
            text = " ".join(match.split()).strip()
            if len(text) >= 25:
                sentences.append((text, i))
    if not sentences:
        return {"ok": False, "answer": "", "citations": [],
                "note": "snippet insufficienti per una sintesi estrattiva"}
    docs = [{"title": text, "description": ""} for text, _ in sentences]
    relevance = tfidf_scores(query, docs)
    q_tokens = set(tokenize(query))
    scored = []
    for (text, src_idx), rel in zip(sentences, relevance):
        cover = (len(q_tokens & set(tokenize(text))) / len(q_tokens)
                 if q_tokens else 0.0)
        length_bonus = 1.0 if 40 <= len(text) <= 280 else 0.6
        scored.append((0.7 * rel + 0.3 * cover, length_bonus,
                       text, src_idx))
    scored.sort(key=lambda s: (-(s[0] * s[1]), s[2]))
    chosen, seen_src, used_text = [], set(), set()
    for score, _lb, text, src_idx in scored:
        norm = " ".join(tokenize(text))[:80]
        if norm in used_text:
            continue
        # Diversita: prima una frase per fonte, poi eventuali seconde.
        if src_idx in seen_src and len(chosen) < max_sentences - 1 \
                and len(seen_src) < len(sources):
            continue
        chosen.append({"text": text, "source_index": src_idx,
                       "citation": f"[{src_idx + 1}]",
                       "score": round(score, 4)})
        seen_src.add(src_idx)
        used_text.add(norm)
        if len(chosen) >= max_sentences:
            break
    answer = " ".join(f"{c['text']} {c['citation']}" for c in chosen)
    return {"ok": True, "answer": answer, "sentences": chosen,
            "citations": [c["citation"] for c in chosen],
            "method": "estrattiva TF-IDF, frasi verbatim dagli snippet"}


def ai_search_ranked(query: str, results_by_provider: dict,
                     weighter: ProviderWeighter | None = None,
                     diversify: float = 0.0, vocabulary=None,
                     max_sources: int = 10) -> dict:
    """Pipeline completa offline su risultati gia raccolti dai provider:
    piano -> merge RRF/dedup -> ranking ML+explain -> sintesi citata."""
    if not str(query).strip():
        return {"ok": False, "error": "query vuota"}
    plan = plan_search(query, vocabulary=vocabulary, weighter=weighter)
    merged = merge_sources(results_by_provider, weighter)
    ranked = rank_sources(query, merged, weighter=weighter,
                          diversify=diversify, vocabulary=vocabulary)
    top = ranked[:max(1, max_sources)]
    clusters = cluster_results(top)
    synthesis = extractive_answer(query, top)
    sources = [{"title": s["title"], "url": s["url"],
                "snippet": s["snippet"], "provider": s["provider"],
                "providers": s.get("providers", [s["provider"]]),
                "score": s["score"], "explain": s.get("explain", "")}
               for s in top]
    return {"ok": True, "provider": "multi-ranked", "query": query,
            "plan": {"intent": plan["intent"],
                     "provider_order": plan["provider_order"],
                     "variants": plan["expansion"]["variants"],
                     "terms": plan["expansion"]["terms"][:10]},
            "sources": sources,
            "citations": "\n".join(
                f"[{i}] {s['title']} — {s['url']}"
                for i, s in enumerate(sources, 1)),
            "answer": synthesis.get("answer", ""),
            "synthesis": synthesis,
            "clusters": clusters,
            "merged_count": len(merged)}


class SearchCache:
    """Cache LRU con TTL per risposte di ricerca (clock iniettabile
    per test deterministici). Chiave: query normalizzata+provider."""

    def __init__(self, max_size: int = 128, ttl_s: float = 900.0,
                 clock=None):
        self.max_size = max(1, int(max_size))
        self.ttl_s = float(ttl_s)
        self._clock = clock or _time.monotonic
        self._data: _OrderedDict = _OrderedDict()
        self.hits = self.misses = 0

    @staticmethod
    def key(query: str, provider: str = "") -> str:
        return f"{provider}:{' '.join(tokenize(query))}"

    def get(self, query: str, provider: str = ""):
        key = self.key(query, provider)
        entry = self._data.get(key)
        if entry is None:
            self.misses += 1
            return None
        stored_at, value = entry
        if self._clock() - stored_at > self.ttl_s:
            del self._data[key]
            self.misses += 1
            return None
        self._data.move_to_end(key)
        self.hits += 1
        return value

    def put(self, query: str, value, provider: str = "") -> None:
        key = self.key(query, provider)
        self._data[key] = (self._clock(), value)
        self._data.move_to_end(key)
        while len(self._data) > self.max_size:
            self._data.popitem(last=False)

    def stats(self) -> dict:
        total = self.hits + self.misses
        return {"size": len(self._data), "hits": self.hits,
                "misses": self.misses,
                "hit_rate": round(self.hits / total, 4) if total else 0.0}


class ProviderFeedback:
    """Feedback utente -> pesi provider + reward per risultato.

    click/download = 1, dwell lungo = parziale, skip = 0.2, errore
    provider = 0 con penalita. Serializzabile per persistenza locale.
    """

    def __init__(self, weighter: ProviderWeighter | None = None):
        self.weighter = weighter or ProviderWeighter(AI_PROVIDERS)
        self.events = 0

    def record(self, provider: str, action: str,
               latency_ms: float | None = None) -> float:
        rewards = {"click": 1.0, "download": 1.0, "dwell": 0.7,
                   "impression": 0.4, "skip": 0.2, "error": 0.0}
        if action not in rewards:
            raise ValueError(f"azione sconosciuta: {action}")
        reward = rewards[action]
        self.weighter.update(provider, reward, latency_ms=latency_ms,
                             error=(action == "error"), decay=0.995)
        self.events += 1
        return reward

    def routing(self, query: str) -> dict:
        plan = plan_search(query, weighter=self.weighter)
        return {"order": plan["provider_order"],
                "weights": self.weighter.weights(list(AI_PROVIDERS)),
                "events": self.events}

    def to_dict(self) -> dict:
        return {"events": self.events, "weighter": self.weighter.to_dict()}

    @classmethod
    def from_dict(cls, data: dict) -> "ProviderFeedback":
        obj = cls(ProviderWeighter.from_dict((data or {}).get("weighter")
                                            or {}))
        obj.events = int((data or {}).get("events", 0))
        return obj


__all__ += ["AI_PROVIDERS", "plan_search", "normalize_source",
            "merge_sources", "rank_sources", "extractive_answer",
            "ai_search_ranked", "SearchCache", "ProviderFeedback"]
