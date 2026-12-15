"""Motore di ricerca, ranking e download di VTool.

Ricerca multi-sito basata su yt-dlp: la query testuale (nome di una
persona/canale oppure parole chiave di un video, es. "video ep")
viene cercata su YouTube e sugli altri estrattori con ricerca
supportati, i risultati vengono aggregati, deduplicati e classificati
con fuzzy matching + bonus dell'agente RL (vedi rl.py). Un URL
diretto (video, canale o playlist di uno dei centinaia di siti
supportati da yt-dlp) viene risolto in contenuti scaricabili.

Nota legale: scarica solo contenuti di cui hai i diritti o con
licenza libera, rispettando i Termini di Servizio dei siti e il
copyright. VTool e' uno strumento generico, come un browser.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from difflib import SequenceMatcher
from pathlib import Path

from .rl import ContextualBandit, bucketize, extract_features

# Estrattori yt-dlp con ricerca testuale nativa usati di default.
# ytsearch = YouTube. Altri siti si raggiungono via URL diretto
# (yt-dlp supporta centinaia di estrattori: Vimeo, Twitch, TikTok,
# Dailymotion, archive.org, siti di emittenti, ecc.).
SEARCH_ENGINES = {
    "youtube": "ytsearch",
    "soundcloud": "scsearch",
}
# Provider di ricerca testuale v0.4 (vedi providers.py): oltre a
# YouTube ci sono Dailymotion, Internet Archive, Wikimedia Commons
# e SoundCloud; Vimeo/Twitch/TikTok si raggiungono via URL diretto.
DEFAULT_SITES = ["youtube", "dailymotion", "archive", "commons",
                 "soundcloud"]
LAST_PROVIDER_ERRORS: dict = {}


@dataclass
class VideoResult:
    id: str
    title: str
    url: str
    channel: str = ""
    channel_url: str = ""
    duration: int | None = None        # secondi
    views: int | None = None
    thumbnail: str = ""
    platform: str = "youtube"
    upload_date: str = ""
    description: str = ""
    score: float = 0.0                  # punteggio finale di ranking
    text_score: float = 0.0             # sola corrispondenza testuale
    vision_signal: float = 0.0          # segnale OpenCV/YOLOv5 (opzionale)
    detections: list = field(default_factory=list)
    vision: dict = field(default_factory=dict)   # qualità/query_relevance
    channel_score: float = 0.0          # match query <-> canale
    rl_bonus: float = 0.0               # contributo RL allo score
    score_breakdown: dict = field(default_factory=dict)  # scomposizione
    scene: dict = field(default_factory=dict)  # volti/scena OpenCV/YOLO
    preview_url: str = ""               # stream diretto mp4/webm se noto
    embed_url: str = ""                 # embed youtube-nocookie se YouTube
    matched_keywords: list = field(default_factory=list)
    matched_entities: list = field(default_factory=list)
    intent_match: float = 0.0
    keyword_bonus: float = 0.0
    rrf_score: float = 0.0              # fusione ricerca approfondita
    found_in_passes: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def state_key(self) -> str:
        return bucketize(self.text_score, self.views, self.duration,
                         self.platform, channel_score=self.channel_score,
                         upload_date=self.upload_date,
                         vision_signal=self.vision_signal)

    def features(self):
        """Vettore di feature per l'agente RL (vedi rl.extract_features)."""
        return extract_features(
            text_score=self.text_score, channel_score=self.channel_score,
            views=self.views, duration=self.duration,
            upload_date=self.upload_date, vision_signal=self.vision_signal,
            detections=self.detections)


# ----------------------------------------------------------------------
# Fuzzy matching
# ----------------------------------------------------------------------
_WORD_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def fuzzy_score(query: str, title: str, channel: str = "") -> float:
    """Corrispondenza query <-> titolo/canale in [0, 1].

    Combina: copertura dei token della query nel titolo, somiglianza
    sequenziale (difflib), bonus se la query intera compare nel
    titolo o coincide col nome del canale (ricerca per persona/canale).
    """
    q = query.strip().lower()
    if not q:
        return 0.0
    title_l = title.lower()
    channel_l = channel.lower()
    q_tokens = _tokens(q)
    t_tokens = set(_tokens(title_l))
    c_tokens = set(_tokens(channel_l))

    if q_tokens:
        in_title = sum(1 for t in q_tokens if t in t_tokens) / len(q_tokens)
        in_channel = sum(1 for t in q_tokens if t in c_tokens) / len(q_tokens)
    else:
        in_title = in_channel = 0.0

    seq = SequenceMatcher(None, q, title_l).ratio()
    score = 0.55 * in_title + 0.20 * seq + 0.25 * in_channel

    if q in title_l:
        score += 0.15
    if channel_l and (q == channel_l or q in channel_l):
        score += 0.20
    # Episodi: "video ep 3" deve premiare titoli con quel numero.
    ep = re.search(r"\bep(?:isodio)?\.?\s*(\d+)\b", q)
    if ep and re.search(rf"\b(?:ep|episodio|parte|part)\.?\s*{ep.group(1)}\b",
                        title_l):
        score += 0.15
    return max(0.0, min(1.0, score))


# ----------------------------------------------------------------------
# Ricerca multi-sito via yt-dlp
# ----------------------------------------------------------------------
def _ydl(opts: dict | None = None):
    try:
        from yt_dlp import YoutubeDL
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "yt-dlp non installato: pip install yt-dlp") from exc
    base = {"quiet": True, "no_warnings": True, "skip_download": True,
            "extract_flat": "in_playlist", "socket_timeout": 20}
    if opts:
        base.update(opts)
    return YoutubeDL(base)


def _entry_to_result(entry: dict, platform: str) -> VideoResult | None:
    if not entry:
        return None
    url = entry.get("webpage_url") or entry.get("url") or ""
    if url and not url.startswith("http"):
        url = f"https://www.youtube.com/watch?v={entry.get('id', '')}"
    if not url:
        return None
    thumbs = entry.get("thumbnails") or []
    thumb = entry.get("thumbnail") or (thumbs[-1].get("url", "")
                                       if thumbs else "")
    vid = str(entry.get("id") or "")
    embed = (f"https://www.youtube-nocookie.com/embed/{vid}"
             if vid and ("youtube" in url or "youtu.be" in url) else "")
    preview = url if url.lower().split("?")[0].endswith(
        (".mp4", ".webm", ".m3u8")) else ""
    return VideoResult(
        id=vid or url, embed_url=embed, preview_url=preview,
        title=entry.get("title") or "(senza titolo)",
        url=url,
        channel=entry.get("channel") or entry.get("uploader") or "",
        channel_url=entry.get("channel_url")
        or entry.get("uploader_url") or "",
        duration=entry.get("duration"),
        views=entry.get("view_count"),
        thumbnail=thumb or "",
        platform=(entry.get("extractor_key") or platform).lower(),
        upload_date=entry.get("upload_date") or "",
        description=(entry.get("description") or "")[:400],
    )


def search(query: str, limit: int = 20,
           engines: list[str] | None = None,
           sites: list[str] | None = None,
           deep: bool = False, max_variants: int = 8,
           analysis=None, search_fn=None) -> list[VideoResult]:
    """Cerca `query` su più siti e restituisce risultati aggregati.

    Provider v0.4 (providers.py): YouTube, Dailymotion, Internet
    Archive, Wikimedia Commons, SoundCloud; Vimeo/Twitch/TikTok e
    centinaia di altri siti via URL diretto yt-dlp. Un provider che
    fallisce non blocca gli altri: gli errori finiscono in
    LAST_PROVIDER_ERRORS. Se `query` è un URL viene risolto diretto.
    """
    query = query.strip()
    if deep and not query.startswith(("http://", "https://")):
        return search_deep(query, limit=limit, sites=sites or engines,
                           max_variants=max_variants, analysis=analysis,
                           search_fn=search_fn)
    results: list[VideoResult] = []
    seen: set[str] = set()

    def add(entry: dict, platform: str) -> None:
        r = _entry_to_result(entry, platform)
        if r and r.url not in seen:
            seen.add(r.url)
            results.append(r)

    if query.startswith(("http://", "https://")):
        with _ydl() as ydl:
            info = ydl.extract_info(query, download=False)
        entries = info.get("entries") if info else None
        if entries:
            for e in entries[:limit]:
                if e:
                    add(e, info.get("extractor_key", "web"))
        elif info:
            add(info, info.get("extractor_key", "web"))
        return results

    chosen = sites or engines or DEFAULT_SITES
    from .providers import search_all
    dicts, errors = search_all(query, sites=chosen, limit=limit)
    LAST_PROVIDER_ERRORS.clear()
    LAST_PROVIDER_ERRORS.update(errors)
    for d in dicts:
        add(d, d.get("platform", "web"))
    return results


def annotate_query_match(results, analysis) -> None:
    """Annota matched_keywords/entities/intent su ogni risultato."""
    from .query import match_metadata
    for r in results:
        meta = match_metadata(analysis, r.title, r.channel, r.description)
        r.matched_keywords = meta["matched_keywords"]
        r.matched_entities = meta["matched_entities"]
        r.intent_match = meta["intent_match"]
        r.keyword_bonus = meta["keyword_bonus"]


def search_deep(query: str, limit: int = 20, sites=None,
                max_variants: int = 8, analysis=None,
                search_fn=None) -> list[VideoResult]:
    """Ricerca approfondita multi-pass con fusione RRF pesata.

    Pass 1 query originale su tutti i provider, pass 2 varianti
    espanse (sinonimi/traduzioni/frase esatta), pass 3 entita'/canale,
    pass 4 correlati dai migliori risultati. Early stop dopo il pass 1
    se ci sono gia' abbastanza risultati eccellenti. ``search_fn`` e'
    iniettabile per i test offline: f(query, limit, sites) -> risultati.
    """
    from .query import (analyze_query, build_search_plan,
                        reciprocal_rank_fusion, related_queries)
    analysis = analysis or analyze_query(query, max_variants=max_variants)
    plan = build_search_plan(analysis, max_variants=max_variants)
    fetch = search_fn or (lambda q, lim, st: search(q, limit=lim, sites=st))
    per_query = max(8, min(limit, 20))
    ranked_lists = []
    fused: list[VideoResult] = []
    for search_pass in plan:
        queries = list(search_pass.queries)
        if search_pass.dynamic:
            if not fused:
                continue
            queries = related_queries(fused, analysis, limit=2)
        for variant in queries:
            try:
                found = fetch(variant.text, per_query, sites) or []
            except Exception:
                found = []  # un pass/variante giu' non blocca gli altri
            if found:
                ranked_lists.append(
                    (found, search_pass.weight * variant.weight))
        if ranked_lists:
            fused = reciprocal_rank_fusion(ranked_lists)
        # Early stop: pass 1 gia' eccellente e abbondante.
        if search_pass.number == 1 and len(fused) >= min(limit, 10):
            excellent = sum(1 for r in fused
                            if fuzzy_score(query, r.title, r.channel) >= 0.9)
            if excellent >= min(limit, 10):
                break
    annotate_query_match(fused, analysis)
    # Ordine finale: RRF + bonus keyword/entita' (precisione preservata:
    # il bonus e' piccolo e solo per match reali nei metadati).
    fused.sort(key=lambda r: r.rrf_score + r.keyword_bonus / 10.0,
               reverse=True)
    return fused[:max(limit * 2, limit)]


# Pesi dello scoring matematico (somma = 1.0, vedi README).
SCORE_WEIGHTS = {
    "testo": 0.38,        # TF-IDF-like + fuzzy
    "canale": 0.14,       # match query <-> canale
    "popolarita": 0.10,   # log10(views) normalizzato
    "recency": 0.08,      # decadimento esponenziale eta
    "durata": 0.08,       # gaussiana su log-durata, ottimo ~10 min
    "visione": 0.10,      # segnale OpenCV/YOLOv5 + scena/volti
    "rl": 0.12,           # (tanh(Q+lineare)+1)/2
}


def _idf_map(results: list[VideoResult]) -> dict[str, float]:
    """IDF sui titoli del set: token rari pesano piu di quelli comuni."""
    import math
    df: dict[str, int] = {}
    for r in results:
        for tok in set(_tokens(r.title + " " + r.channel)):
            df[tok] = df.get(tok, 0) + 1
    n = max(1, len(results))
    return {tok: math.log(1 + n / (1 + c)) for tok, c in df.items()}


def tfidf_score(query: str, result: VideoResult,
                idf: dict[str, float]) -> float:
    """Overlap pesato IDF query/titolo+canale, normalizzato in [0,1]."""
    q_tokens = _tokens(query)
    if not q_tokens:
        return 0.0
    doc = set(_tokens(result.title)) | set(_tokens(result.channel))
    total = sum(idf.get(tok, 1.0) for tok in q_tokens)
    hit = sum(idf.get(tok, 1.0) for tok in q_tokens if tok in doc)
    return hit / total if total else 0.0


def mathematical_score(result: VideoResult, query: str,
                       idf: dict[str, float],
                       bandit: ContextualBandit | None = None) -> dict:
    """Score finale rigoroso in [0,1] con scomposizione completa.

    score = clamp( sum_i w_i * x_i + adj_canale , 0, 1 )
    con x_i in [0,1] e pesi SCORE_WEIGHTS (somma 1). adj_canale =
    -0.5 se canale bloccato (🚫), +0.05 se preferito (⭐).
    """
    import math
    from .rl import _recency_score
    result.text_score = fuzzy_score(query, result.title, result.channel)
    result.channel_score = (fuzzy_score(query, result.channel,
                                        result.channel)
                            if result.channel else 0.0)
    tfidf = tfidf_score(query, result, idf)
    text = max(0.0, min(1.0, 0.6 * result.text_score + 0.4 * tfidf))
    feats = result.features()
    if bandit is None:
        rl_raw = 0.0
    elif hasattr(bandit, "predict_features"):
        rl_raw = bandit.predict_features(feats.as_list())
    else:
        rl_raw = bandit.predict(result.state_key, feats)
    components = {
        "testo": text,
        "canale": result.channel_score,
        "popolarita": min(1.0, math.log10((result.views or 0) + 1) / 7.0),
        "recency": _recency_score(result.upload_date),
        "durata": feats.duration_norm,
        "visione": max(0.0, min(1.0, result.vision_signal)),
        "rl": (math.tanh(rl_raw) + 1.0) / 2.0,
    }
    weighted = {k: SCORE_WEIGHTS[k] * v for k, v in components.items()}
    adj = (bandit.channel_adjustment(result.channel)
           if bandit is not None and hasattr(bandit, 'channel_adjustment')
           else 0.0)
    kw_bonus = getattr(result, "keyword_bonus", 0.0) or 0.0
    final = max(0.0, min(1.0, sum(weighted.values()) + adj + kw_bonus))
    result.rl_bonus = round(weighted["rl"] - SCORE_WEIGHTS["rl"] / 2, 4)
    result.score = round(final, 4)
    result.score_breakdown = {
        "componenti": {k: round(v, 3) for k, v in components.items()},
        "contributi": {k: round(v, 4) for k, v in weighted.items()},
        "pesi": dict(SCORE_WEIGHTS),
        "tfidf": round(tfidf, 3),
        "q_rl": round(rl_raw, 3),
        "aggiustamento_canale": adj,
        "bonus_parole_chiave": kw_bonus,
        "matched_keywords": list(getattr(result, "matched_keywords", [])),
        "matched_entities": list(getattr(result, "matched_entities", [])),
        "finale": result.score,
    }
    return result.score_breakdown


def explain_score(result: VideoResult) -> str:
    """Scomposizione leggibile dello score (CLI --explain / UI)."""
    b = result.score_breakdown or {}
    if not b:
        return f"score {result.score:.3f} (scomposizione non calcolata)"
    parts = " + ".join(
        f"{k} {b['componenti'][k]:.2f}x{b['pesi'][k]:.2f}"
        f"={b['contributi'][k]:.3f}" for k in SCORE_WEIGHTS)
    adj = b.get("aggiustamento_canale", 0.0)
    return (f"score {b['finale']:.3f} = {parts}"
            + (f" {adj:+.2f} canale" if adj else "")
            + f"  [tfidf {b.get('tfidf', 0):.2f}, Q_RL {b.get('q_rl', 0):+.2f}]")


def rank(results: list[VideoResult], query: str,
         bandit=None, engine: str = "stable") -> list[VideoResult]:
    """Ordina i risultati: motore "stable" (v0.3) o "beta" (v0.4).

    Il motore beta (scoring.py) usa BM25, embedding hashing+cosine,
    cross-feature, calibrazione sigmoidale e bonus di incertezza.
    `bandit` può essere il RL tabulare o un agente DRL/PPO (drl.py).
    """
    from .query import analyze_query
    annotate_query_match(results, analyze_query(query))
    if engine == "beta":
        from .scoring import beta_rank
        ranked = beta_rank(results, query, agent=bandit)
        for r in ranked:  # bonus entita'/keyword anche nel beta
            r.score = round(max(0.0, min(1.0, r.score + r.keyword_bonus)), 4)
        return sorted(ranked, key=lambda r: r.score, reverse=True)
    idf = _idf_map(results)
    for r in results:
        mathematical_score(r, query, idf, bandit)
    return sorted(results, key=lambda r: r.score, reverse=True)


def find_channel(name: str, limit: int = 10) -> dict:
    """Trova il canale di una persona/nome e i suoi video recenti."""
    results = search(name, limit=max(limit * 2, 20))
    ranked = rank(results, name)
    channels: dict[str, dict] = {}
    for r in ranked:
        if not r.channel:
            continue
        c = channels.setdefault(r.channel, {
            "channel": r.channel, "channel_url": r.channel_url,
            "match": fuzzy_score(name, r.channel, r.channel),
            "videos": [],
        })
        if len(c["videos"]) < limit:
            c["videos"].append(r)
    ordered = sorted(channels.values(), key=lambda c: c["match"],
                     reverse=True)
    return {"query": name, "channels": ordered,
            "best": ordered[0] if ordered else None}


# ----------------------------------------------------------------------
# Download
# ----------------------------------------------------------------------
def download(url: str, out_dir: str | Path = "downloads",
             quality: str = "best", audio_only: bool = False,
             subtitles: bool = False, playlist_limit: int | None = None,
             progress_hook=None, allow_8k: bool = False,
             verify: bool = False) -> dict:
    """Scarica un video/canale/playlist con yt-dlp.

    quality: "best", "4320"/"8k" (solo con allow_8k=True, beta),
    "2160", "1440", "1080", "720", "480", "360" (altezza max).
    L'8K esiste solo se la sorgente lo offre davvero: VTool non crea
    8K dal nulla e con verify=True controlla con OpenCV risoluzione
    reale e sospetto upscale (quality.py).
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if str(quality).lower() in ("8k", "4320") and not allow_8k:
        raise ValueError(
            "Download 8K in beta: attiva beta_8k nelle impostazioni "
            "o passa allow_8k=True")
    if str(quality).lower() == "8k":
        quality = "4320"
    if audio_only:
        fmt = "bestaudio/best"
    elif quality == "best":
        fmt = "bestvideo*+bestaudio/best"
    else:
        fmt = (f"bestvideo*[height<={quality}]+bestaudio/"
               f"best[height<={quality}]/best")
    opts = {
        "format": fmt,
        "outtmpl": str(out / "%(uploader)s - %(title)s [%(id)s].%(ext)s"),
        "merge_output_format": "mp4",
        "noplaylist": playlist_limit is None,
        "ignoreerrors": True,
        "retries": 3,
    }
    if playlist_limit:
        opts["playlistend"] = playlist_limit
    if subtitles:
        opts.update({"writesubtitles": True, "writeautomaticsub": True,
                     "subtitleslangs": ["it", "en"]})
    if audio_only:
        opts["postprocessors"] = [{
            "key": "FFmpegExtractAudio", "preferredcodec": "mp3",
            "preferredquality": "192"}]
    if progress_hook:
        opts["progress_hooks"] = [progress_hook]

    from yt_dlp import YoutubeDL
    with YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
    files = sorted(str(p) for p in out.iterdir() if p.is_file())
    result = {"url": url, "title": (info or {}).get("title", ""),
              "out_dir": str(out), "files": files, "quality": quality}
    if verify and files:
        from .quality import verify_media
        expected = int(quality) if str(quality).isdigit() else None
        result["verification"] = verify_media(files[-1],
                                              expected_height=expected)
    return result


def record_feedback(bandit: ContextualBandit, result: VideoResult,
                    event: str, watch_seconds: float | None = None) -> float:
    """Feedback influente: 👍👎⭐🚫🎯🐌⚡ download/open/skip.

    block_channel/favorite agiscono anche sul canale (penalita/bonus
    permanenti nello scoring), oltre alla reward RL immediata.
    """
    if event == "block_channel" and hasattr(bandit, "block_channel"):
        bandit.block_channel(result.channel)
    elif event == "favorite" and hasattr(bandit, "favorite_channel"):
        bandit.favorite_channel(result.channel)
    if hasattr(bandit, "update_features"):
        return bandit.update_features(result.features().as_list(),
                                      event=event)
    return bandit.update(result.state_key, event=event,
                         features=result.features(),
                         watch_seconds=watch_seconds,
                         duration=result.duration)
