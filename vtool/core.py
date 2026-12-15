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
}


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
    rl_bonus: float = 0.0               # bonus agente RL applicato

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
    return VideoResult(
        id=str(entry.get("id") or url),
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
           engines: list[str] | None = None) -> list[VideoResult]:
    """Cerca `query` sui siti supportati e restituisce risultati grezzi.

    Se `query` e' un URL, lo risolve direttamente (video singolo,
    canale o playlist su qualsiasi sito supportato da yt-dlp).
    """
    query = query.strip()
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

    for name in (engines or list(SEARCH_ENGINES)):
        prefix = SEARCH_ENGINES.get(name)
        if not prefix:
            continue
        try:
            with _ydl() as ydl:
                info = ydl.extract_info(f"{prefix}{limit}:{query}",
                                        download=False)
        except Exception:
            continue  # un sito giu' non deve bloccare gli altri
        for e in (info or {}).get("entries") or []:
            if e:
                add(e, name)
    return results


def rank(results: list[VideoResult], query: str,
         bandit: ContextualBandit | None = None) -> list[VideoResult]:
    """Ordina per rilevanza: testo + popolarita' + RL + visione."""
    import math
    for r in results:
        r.text_score = fuzzy_score(query, r.title, r.channel)
        r.channel_score = fuzzy_score(query, r.channel, r.channel) \
            if r.channel else 0.0
        pop = min(0.10, math.log10((r.views or 0) + 1) / 80.0)
        r.rl_bonus = (bandit.bonus(r.state_key, r.features())
                      if bandit else 0.0)
        r.score = r.text_score + pop + r.rl_bonus + 0.10 * r.vision_signal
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
             progress_hook=None) -> dict:
    """Scarica un video/canale/playlist con yt-dlp.

    quality: "best", "1080", "720", "480", "360" (altezza max).
    Restituisce un riepilogo con i file scaricati.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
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
    return {"url": url, "title": (info or {}).get("title", ""),
            "out_dir": str(out), "files": files}


def record_feedback(bandit: ContextualBandit, result: VideoResult,
                    event: str, watch_seconds: float | None = None) -> float:
    """Registra un evento utente (download/like/dislike/skip/open)."""
    return bandit.update(result.state_key, event=event,
                         features=result.features(),
                         watch_seconds=watch_seconds,
                         duration=result.duration)
