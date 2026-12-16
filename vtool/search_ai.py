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
