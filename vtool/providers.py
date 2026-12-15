"""Provider di ricerca video: API pubbliche + yt-dlp, con errori isolati.

- Dailymotion, Internet Archive e Wikimedia Commons: API HTTP pubbliche
  senza chiave, parsate da funzioni pure (``parse_*``) testabili con
  fixture, senza rete.
- YouTube e SoundCloud: ricerca testuale via yt-dlp (``ytsearch`` /
  ``scsearch``), import guardato.
- Vimeo, Twitch, TikTok: nessuna ricerca testuale pubblica affidabile;
  raggiungibili solo incollando un URL diretto (yt-dlp lo risolve).

Ogni risultato e' un dict con le stesse chiavi di
``core.VideoResult`` (id, title, url, channel, ...), quindi
``VideoResult(**d)`` funziona. Un provider che fallisce finisce nel
dict degli errori e non blocca gli altri. ``fetcher(url) -> dict`` e'
iniettabile per i test; il default usa urllib con User-Agent e timeout.
"""
from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from datetime import datetime, timezone

USER_AGENT = "VTool/0.3 (+https://github.com/outfrancesco51-collab/VTool)"
TIMEOUT = 15

PROVIDER_INFO = {
    "youtube": {"name": "YouTube", "search": True, "url_only": False,
                "via": "yt-dlp ytsearch", "note": "Ricerca testuale via yt-dlp."},
    "dailymotion": {"name": "Dailymotion", "search": True, "url_only": False,
                    "via": "API pubblica api.dailymotion.com",
                    "note": "Ricerca testuale via API, senza chiave."},
    "archive": {"name": "Internet Archive", "search": True, "url_only": False,
                "via": "advancedsearch.php (JSON)",
                "note": "Solo mediatype:movies; contenuti liberi/archivio."},
    "commons": {"name": "Wikimedia Commons", "search": True, "url_only": False,
                "via": "API MediaWiki generator=search filetype:video",
                "note": "Video con licenza libera."},
    "soundcloud": {"name": "SoundCloud", "search": True, "url_only": False,
                   "via": "yt-dlp scsearch",
                   "note": "Audio, non video; ricerca via yt-dlp."},
    "vimeo": {"name": "Vimeo", "search": False, "url_only": True,
              "via": "URL diretto (yt-dlp)",
              "note": "URL-only: incolla il link del video."},
    "twitch": {"name": "Twitch", "search": False, "url_only": True,
               "via": "URL diretto (yt-dlp)",
               "note": "URL-only: incolla il link di VOD/clip."},
    "tiktok": {"name": "TikTok", "search": False, "url_only": True,
               "via": "URL diretto (yt-dlp)",
               "note": "URL-only: incolla il link del video."},
}
DEFAULT_SITES = ["youtube", "dailymotion", "archive", "commons", "soundcloud"]


def _result(**kw) -> dict:
    """Dict risultato con tutte le chiavi di VideoResult e default sani."""
    base = {"id": "", "title": "(senza titolo)", "url": "", "channel": "",
            "channel_url": "", "duration": None, "views": None,
            "thumbnail": "", "platform": "", "upload_date": "",
            "description": "", "score": 0.0, "text_score": 0.0,
            "vision_signal": 0.0, "detections": [], "vision": {},
            "channel_score": 0.0, "rl_bonus": 0.0, "score_breakdown": {},
            "scene": {}, "preview_url": "", "embed_url": ""}
    base.update({k: v for k, v in kw.items() if k in base})
    if not base["id"]:
        base["id"] = base["url"]
    if base["duration"] is not None:
        try:
            base["duration"] = int(float(base["duration"]))
        except (TypeError, ValueError):
            base["duration"] = None
    if base["views"] is not None:
        try:
            base["views"] = int(base["views"])
        except (TypeError, ValueError):
            base["views"] = None
    base["description"] = (base["description"] or "")[:400]
    return base


def _strip_html(text) -> str:
    return re.sub(r"<[^>]+>", "", str(text or "")).strip()


# ----------------------------------------------------------------------
# Parser puri (nessuna rete: payload dict -> list[dict])
# ----------------------------------------------------------------------
def parse_dailymotion(payload: dict) -> list[dict]:
    """Parsa la risposta di api.dailymotion.com/videos?search=..."""
    out = []
    for item in (payload or {}).get("list") or []:
        if not isinstance(item, dict) or not item.get("url"):
            continue
        owner = item.get("owner") or {}
        if isinstance(owner, str):
            owner = {"screenname": owner}
        created = item.get("created_time")
        upload = ""
        if isinstance(created, (int, float)) and created > 0:
            upload = datetime.fromtimestamp(
                created, tz=timezone.utc).strftime("%Y%m%d")
        out.append(_result(
            id=str(item.get("id") or ""), title=item.get("title") or "(senza titolo)",
            url=item["url"], channel=owner.get("screenname") or "",
            channel_url=owner.get("url") or "", duration=item.get("duration"),
            views=item.get("views_total"),
            thumbnail=item.get("thumbnail_360_url")
            or item.get("thumbnail_url") or "",
            platform="dailymotion", upload_date=upload,
            description=_strip_html(item.get("description")),
            embed_url=item.get("embed_url") or ""))
    return out


def parse_archive(payload: dict) -> list[dict]:
    """Parsa advancedsearch.php di archive.org (response.docs)."""
    docs = ((payload or {}).get("response") or {}).get("docs") or []
    out = []
    for doc in docs:
        if not isinstance(doc, dict) or not doc.get("identifier"):
            continue
        ident = str(doc["identifier"])
        creator = doc.get("creator") or ""
        if isinstance(creator, list):
            creator = ", ".join(str(c) for c in creator)
        desc = doc.get("description") or ""
        if isinstance(desc, list):
            desc = " ".join(str(d) for d in desc)
        date = str(doc.get("date") or "")[:10].replace("-", "")
        out.append(_result(
            id=ident, title=doc.get("title") or ident,
            url=f"https://archive.org/details/{ident}",
            channel=str(creator), duration=doc.get("runtime"),
            views=doc.get("downloads"),
            thumbnail=f"https://archive.org/services/img/{ident}",
            platform="archive",
            upload_date=date if len(date) == 8 and date.isdigit() else "",
            description=_strip_html(desc)))
    return out


def parse_commons(payload: dict) -> list[dict]:
    """Parsa l'API MediaWiki di Commons (query.pages + imageinfo)."""
    pages = ((payload or {}).get("query") or {}).get("pages") or {}
    if isinstance(pages, dict):
        pages = list(pages.values())
    out = []
    for page in pages:
        if not isinstance(page, dict):
            continue
        infos = page.get("imageinfo") or []
        info = infos[0] if infos and isinstance(infos[0], dict) else {}
        url = info.get("descriptionurl") or info.get("url") or ""
        if not url:
            continue
        meta = info.get("extmetadata") or {}

        def meta_value(key):
            entry = meta.get(key) or {}
            return _strip_html(entry.get("value")) if isinstance(entry, dict) else ""

        title = str(page.get("title") or "").removeprefix("File:")
        title = re.sub(r"\.(webm|ogv|ogg|mp4|mov)$", "", title, flags=re.I)
        direct = info.get("url") or ""
        out.append(_result(
            id=str(page.get("pageid") or title), title=title or "(senza titolo)",
            url=url, channel=meta_value("Artist"), duration=info.get("duration"),
            thumbnail=info.get("thumburl") or "", platform="commons",
            description=meta_value("ImageDescription"),
            preview_url=direct if direct.lower().split("?")[0].endswith(
                (".mp4", ".webm", ".ogv")) else ""))
    return out


# ----------------------------------------------------------------------
# Fetch HTTP (iniettabile) e costruzione URL API
# ----------------------------------------------------------------------
def _default_fetcher(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT,
                                               "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        return json.loads(resp.read().decode("utf-8", "replace"))


def _api_url(site: str, query: str, limit: int) -> str:
    q = urllib.parse.quote_plus(query)
    if site == "dailymotion":
        fields = ("id,title,url,owner.screenname,owner.url,duration,"
                  "views_total,thumbnail_360_url,created_time,description,"
                  "embed_url")
        return (f"https://api.dailymotion.com/videos?fields={fields}"
                f"&search={q}&limit={limit}&sort=relevance")
    if site == "archive":
        fl = "&fl[]=identifier&fl[]=title&fl[]=creator&fl[]=downloads" \
             "&fl[]=date&fl[]=description&fl[]=runtime"
        return ("https://archive.org/advancedsearch.php?"
                f"q={urllib.parse.quote_plus(query + ' AND mediatype:movies')}"
                f"{fl}&rows={limit}&output=json")
    if site == "commons":
        return ("https://commons.wikimedia.org/w/api.php?action=query"
                "&format=json&generator=search"
                f"&gsrsearch={urllib.parse.quote_plus(query + ' filetype:video')}"
                f"&gsrnamespace=6&gsrlimit={limit}&prop=imageinfo"
                "&iiprop=url|size|extmetadata|mediatype"
                "&iiurlwidth=360")
    raise ValueError(f"provider senza API HTTP: {site}")


_PARSERS = {"dailymotion": parse_dailymotion, "archive": parse_archive,
            "commons": parse_commons}
_YTDLP_SEARCH = {"youtube": "ytsearch", "soundcloud": "scsearch"}


def _search_ytdlp(site: str, query: str, limit: int) -> list[dict]:
    """Ricerca YouTube/SoundCloud via yt-dlp (import guardato)."""
    try:
        from yt_dlp import YoutubeDL
    except ImportError as exc:
        raise RuntimeError("yt-dlp non installato: pip install yt-dlp") from exc
    opts = {"quiet": True, "no_warnings": True, "skip_download": True,
            "extract_flat": "in_playlist", "socket_timeout": TIMEOUT}
    with YoutubeDL(opts) as ydl:
        info = ydl.extract_info(f"{_YTDLP_SEARCH[site]}{limit}:{query}",
                                download=False)
    out = []
    for entry in (info or {}).get("entries") or []:
        if not entry:
            continue
        url = entry.get("webpage_url") or entry.get("url") or ""
        if not url.startswith("http"):
            continue
        thumbs = entry.get("thumbnails") or []
        vid = str(entry.get("id") or "")
        out.append(_result(
            id=vid, title=entry.get("title") or "(senza titolo)", url=url,
            channel=entry.get("channel") or entry.get("uploader") or "",
            channel_url=entry.get("channel_url")
            or entry.get("uploader_url") or "",
            duration=entry.get("duration"), views=entry.get("view_count"),
            thumbnail=entry.get("thumbnail")
            or (thumbs[-1].get("url", "") if thumbs else ""),
            platform=site, upload_date=entry.get("upload_date") or "",
            description=entry.get("description") or "",
            embed_url=(f"https://www.youtube-nocookie.com/embed/{vid}"
                       if site == "youtube" and vid else "")))
    return out


def search_all(query: str, sites=None, limit: int = 20,
               fetcher=None) -> tuple[list[dict], dict[str, str]]:
    """Cerca su più provider; restituisce (risultati, errori per provider).

    ``limit`` e' per-provider (clamp 1..50). Risultati deduplicati per
    URL. Con ``fetcher`` iniettato (test) i provider yt-dlp vengono
    saltati con errore esplicito, cosi' nessuna rete reale parte.
    """
    query = (query or "").strip()
    limit = max(1, min(50, int(limit or 20)))
    sites = [str(s).strip().lower() for s in (sites or DEFAULT_SITES)]
    fetch = fetcher or _default_fetcher
    results, errors, seen = [], {}, set()
    if not query:
        return [], {s: "query vuota" for s in sites}
    for site in sites:
        info = PROVIDER_INFO.get(site)
        if info is None:
            errors[site] = "provider sconosciuto"
            continue
        if info["url_only"]:
            errors[site] = f"{info['name']} e' URL-only: incolla un link diretto"
            continue
        try:
            if site in _PARSERS:
                found = _PARSERS[site](fetch(_api_url(site, query, limit)))
            elif fetcher is not None:
                errors[site] = "richiede yt-dlp (saltato con fetcher iniettato)"
                continue
            else:
                found = _search_ytdlp(site, query, limit)
        except Exception as exc:  # un provider giu' non blocca gli altri
            errors[site] = f"{type(exc).__name__}: {exc}"
            continue
        for item in found[:limit]:
            key = item["url"].rstrip("/").lower()
            if key and key not in seen:
                seen.add(key)
                results.append(item)
    return results, errors
