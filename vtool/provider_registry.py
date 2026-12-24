"""Registro provider estensibile + ricerca espansa paginata parallela.

Onestà: NON promettiamo "migliaia di siti garantiti". La copertura reale
dipende da (a) API pubbliche senza chiave integrate qui, (b) extractor
yt-dlp installati sul sistema dell'utente (centinaia di siti URL-only /
alcuni search), (c) disponibilità/rate-limit dei servizi. Ogni risultato
porta percentuale di match spiegata e anteprima quando il provider la dà.
"""
from __future__ import annotations

import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed

from .advanced_search import canonical_url, expand_query_variants, rerank_results
from .providers import DEFAULT_SITES, PROVIDER_INFO, search_all

# Motori di ricerca testuale esposti da yt-dlp (prefissi noti).
YTDLP_SEARCH_ENGINES = {
    "ytsearch": "YouTube", "scsearch": "SoundCloud",
    "ytsearchdate": "YouTube (data)", "gvsearch": "Google Video (legacy)",
    "nicosearch": "Niconico", "bilisearch": "Bilibili",
    "dmsearch": "Dailymotion", "vimeosearch": "Vimeo",
    "twitchsearch": "Twitch", "rumblesearch": "Rumble",
}


def _tokens(text: str) -> set[str]:
    text = unicodedata.normalize("NFKD", (text or "").lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return set(re.findall(r"[a-z0-9]{2,}", text))


def registry(include_extractors: bool = True) -> dict:
    """Catalogo provider: API pubbliche + extractor yt-dlp installati."""
    providers = []
    for key, info in PROVIDER_INFO.items():
        providers.append({"id": key, "kind": "public-api"
                          if "API" in info["via"] else "yt-dlp-search"
                          if info["search"] else "url-only",
                          "search": bool(info["search"]),
                          "default": key in DEFAULT_SITES, **info})
    extractors = {"available": False, "count": 0, "items": [],
                  "note": "yt-dlp non installato: copertura URL-only ridotta"}
    if include_extractors:
        try:
            from core.vtool_dlp import extractor_registry, ytdlp_available
            avail = ytdlp_available()
            if avail.get("available"):
                reg = extractor_registry()
                items = reg.get("extractors") or reg.get("items") or []
                extractors = {"available": True, "count": len(items),
                              "items": items[:2000],
                              "version": avail.get("version"),
                              "note": "Extractor yt-dlp installati: la "
                                      "maggior parte è URL-only, pochi "
                                      "supportano ricerca testuale."}
        except Exception as exc:  # registro mai bloccante
            extractors["note"] = f"registro extractor non letto: {exc}"
    return {
        "providers": providers,
        "search_engines_ytdlp": [{"prefix": k, "name": v}
                                 for k, v in YTDLP_SEARCH_ENGINES.items()],
        "extractors": extractors,
        "honest_note": "Nessuna garanzia di 'migliaia di siti': i siti "
                       "raggiungibili sono quelli delle API pubbliche "
                       "sopra più gli extractor yt-dlp installati; "
                       "ricerca testuale solo dove il provider la offre, "
                       "altrove URL diretto. Rispetta termini e copyright.",
    }


def match_explain(query: str, result: dict) -> dict:
    """Percentuale di match 0-100 con ragioni leggibili (deterministica)."""
    q = _tokens(query)
    if not q:
        return {"percent": 0, "reasons": ["query vuota"]}
    title = _tokens(result.get("title", ""))
    channel = _tokens(result.get("channel", ""))
    desc = _tokens(result.get("description", ""))
    title_hit = len(q & title) / len(q)
    chan_hit = len(q & channel) / len(q)
    desc_hit = len(q & desc) / len(q)
    phrase = 1.0 if query.strip().lower() in (result.get("title") or "").lower() else 0.0
    score = float(result.get("score") or 0.0)
    score_norm = score / 100.0 if score > 1.5 else max(0.0, min(1.0, score))
    pct = round(100 * (0.45 * title_hit + 0.15 * phrase + 0.10 * chan_hit
                       + 0.10 * desc_hit + 0.20 * score_norm))
    reasons = []
    if title_hit:
        reasons.append(f"{len(q & title)}/{len(q)} parole query nel titolo")
    if phrase:
        reasons.append("frase esatta nel titolo")
    if chan_hit:
        reasons.append("match nel canale/autore")
    if desc_hit:
        reasons.append("match nella descrizione")
    if score_norm:
        reasons.append(f"score ranking provider/AI {score_norm:.2f}")
    if not reasons:
        reasons.append("match debole: solo pertinenza provider")
    return {"percent": max(0, min(100, pct)), "reasons": reasons,
            "components": {"title": round(title_hit, 3),
                           "phrase": phrase, "channel": round(chan_hit, 3),
                           "description": round(desc_hit, 3),
                           "ranking": round(score_norm, 3)}}


def search_expanded(query: str, pages: int = 3, per_page: int = 20,
                    sites: list[str] | None = None, search_fn=None,
                    max_workers: int = 6, max_results: int = 1000) -> dict:
    """Paginazione parallela su varianti query × pagine, dedup + rerank.

    Pagina p chiede limit=per_page*(p+1) al provider e tiene la fetta
    [p*per_page:] — paginazione reale sopra l'API a limite dei provider.
    ``search_fn(query, limit, sites) -> (dicts, errors)`` iniettabile.
    """
    query = (query or "").strip()
    pages = max(1, min(10, int(pages)))
    per_page = max(5, min(50, int(per_page)))
    max_results = max(10, min(1000, int(max_results)))
    if not query:
        return {"query": query, "results": [], "errors": {"query": "vuota"},
                "meta": {"pages": 0, "fetched": 0, "duplicates_removed": 0}}
    variants = expand_query_variants(query, max_variants=max(4, pages * 2))
    fetch = search_fn or (lambda q, lim, st: search_all(q, sites=st, limit=lim))
    tasks = [(v["text"], p) for v in variants[:pages * 2]
             for p in range(pages)]
    raw: list[dict] = []
    errors: dict[str, str] = {}
    fetched = 0

    def run(task):
        text, page = task
        dicts, errs = fetch(text, per_page * (page + 1), sites)
        return text, page, list(dicts or [])[page * per_page:
                                             (page + 1) * per_page], errs or {}

    with ThreadPoolExecutor(max_workers=max(1, min(12, max_workers))) as pool:
        futures = [pool.submit(run, t) for t in tasks]
        for fut in as_completed(futures):
            try:
                _text, _page, dicts, errs = fut.result()
            except Exception as exc:  # un batch giù non blocca gli altri
                errors[f"batch-{len(errors)}"] = str(exc)
                continue
            fetched += len(dicts)
            raw.extend(dicts)
            for k, v in errs.items():
                errors.setdefault(k, v)
    seen: set[str] = set()
    unique = []
    for item in raw:
        key = canonical_url(item.get("url", "")) or item.get("id", "")
        if key and key not in seen:
            seen.add(key)
            unique.append(item)
    ranked, rerank_meta = rerank_results(unique, query)
    out = []
    for item in ranked[:max_results]:
        item = dict(item)
        item["match"] = match_explain(query, item)
        if not item.get("score"):
            # provider senza score: usa match spiegato, dichiarato
            item["score"] = item["match"]["percent"] / 100.0
            item["score_source"] = "match-explain"
        item["preview"] = {"thumbnail": item.get("thumbnail", ""),
                           "preview_url": item.get("preview_url", ""),
                           "embed_url": item.get("embed_url", "")}
        out.append(item)
    return {"query": query, "results": out, "errors": errors,
            "variants": variants,
            "meta": {"pages": pages, "per_page": per_page,
                     "batches": len(tasks), "fetched": fetched,
                     "unique": len(unique),
                     "duplicates_removed": fetched - len(unique),
                     "returned": len(out), "rerank": rerank_meta,
                     "note": "Copertura = API pubbliche + extractor "
                             "installati; nessuna garanzia su numero siti."}}
