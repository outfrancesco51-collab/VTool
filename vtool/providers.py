"""Provider di ricerca video: API pubbliche + yt-dlp, con errori isolati.

- Dailymotion, Internet Archive, Wikimedia Commons, PeerTube (indice
  federato Sepia Search, sepiasearch.org), NASA Image and Video
  Library (images-api.nasa.gov) e Library of Congress (loc.gov,
  formato film-and-videos): API HTTP pubbliche senza chiave, parsate
  da funzioni pure (``parse_*``) testabili con fixture, senza rete.
- YouTube e SoundCloud: ricerca testuale via yt-dlp (``ytsearch`` /
  ``scsearch``), import guardato.
- Vimeo, Twitch, TikTok, TED: nessuna ricerca testuale pubblica
  affidabile (TED non offre un'API di ricerca pubblica); raggiungibili
  solo incollando un URL diretto (yt-dlp lo risolve).
- Esclusi di proposito: Openverse (API pubblica ma solo immagini e
  audio, nessun endpoint video) ed Europeana (richiede una chiave
  ``wskey``): niente provider finti che fallirebbero a runtime.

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
    "peertube": {"name": "PeerTube (Sepia Search)", "search": True,
                 "url_only": False,
                 "via": "API pubblica sepiasearch.org/api/v1/search/videos",
                 "note": "Indice federato PeerTube, senza chiave; "
                         "nsfw=false e risultati NSFW scartati."},
    "nasa": {"name": "NASA Image and Video Library", "search": True,
             "url_only": False,
             "via": "API pubblica images-api.nasa.gov/search",
             "note": "Solo media_type=video, senza chiave; "
                     "contenuti NASA generalmente di pubblico dominio."},
    "loc": {"name": "Library of Congress", "search": True, "url_only": False,
            "via": "API pubblica loc.gov/film-and-videos/?fo=json",
            "note": "Film e video digitalizzati, senza chiave "
                    "(rate limit stretto: ~20 req/min)."},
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
    "openverse": {"name": "Openverse Audio", "search": True, "url_only": False,
              "via": "API pubblica api.openverse.org/v1/audio",
              "note": "Audio con licenza libera, senza chiave."},
    "europeana": {"name": "Europeana", "search": True, "url_only": False,
              "via": "API Europeana (richiede VTOOL_EUROPEANA_KEY)",
              "note": "Attivo solo con chiave utente in env."},
    "ted": {"name": "TED", "search": False, "url_only": True,
            "via": "URL diretto (yt-dlp)",
            "note": "URL-only: nessuna API di ricerca pubblica; "
                    "incolla il link del talk."},
}
DEFAULT_SITES = ["youtube", "dailymotion", "peertube", "archive",
                 "commons", "nasa", "loc", "soundcloud", "openverse"]
# Nomi alternativi accettati in search_all (normalizzati al canonico).
SITE_ALIASES = {"sepia": "peertube", "sepiasearch": "peertube",
                "library_of_congress": "loc",
                "library-of-congress": "loc",
                "libraryofcongress": "loc",
                "wikimedia": "commons", "archive_org": "archive",
                "internet_archive": "archive"}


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


def _join_text(value) -> str:
    """Str/list/dict di metadati eterogenei -> testo piatto pulito."""
    if isinstance(value, (list, tuple)):
        return " ".join(p for p in (_join_text(v) for v in value) if p)
    if isinstance(value, dict):
        value = value.get("name") or value.get("title") or ""
    return _strip_html(value)


def _iso_date(value) -> str:
    """'2024-03-05T..' / '2024-03-05' / '2024-03' / '1942' -> 'YYYYMMDD'.

    Le date parziali sono normalizzate al primo giorno del periodo
    (serve solo per ordinamento/recency); valori non validi -> ''.
    """
    text = str(value or "").strip()
    match = re.match(r"(\d{4})(?:[-/](\d{1,2}))?(?:[-/](\d{1,2}))?", text)
    if not match:
        return ""
    year = int(match.group(1))
    month = int(match.group(2) or 1)
    day = int(match.group(3) or 1)
    try:
        return datetime(year, month, day).strftime("%Y%m%d")
    except ValueError:
        return ""


def _abs_url(base: str, value) -> str:
    """URL assoluto da valore assoluto, protocol-relative o path relativo
    (risolto sull'host di ``base``, es. l'istanza PeerTube d'origine)."""
    text = str(value or "").strip()
    if not text:
        return ""
    if text.startswith("//"):
        return "https:" + text
    if text.startswith(("http://", "https://")):
        return text
    if base.startswith(("http://", "https://")):
        return urllib.parse.urljoin(base, text)
    return ""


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


def parse_peertube(payload: dict) -> list[dict]:
    """Parsa Sepia Search / PeerTube (``data[]`` di /search/videos).

    Sepia restituisce ``thumbnailUrl``/``embedUrl`` assoluti; le singole
    istanze PeerTube usano ``thumbnailPath``/``embedPath`` relativi
    all'istanza che ospita il video (host di ``url``): gestiti entrambi.
    I video marcati ``nsfw`` vengono scartati (la query chiede gia'
    ``nsfw=false``, questo e' il secondo filtro).
    """
    out = []
    for item in (payload or {}).get("data") or []:
        if not isinstance(item, dict) or item.get("nsfw"):
            continue
        url = _abs_url("", item.get("url"))
        if not url:
            continue
        channel = item.get("channel") or {}
        account = item.get("account") or {}
        if not isinstance(channel, dict):
            channel = {}
        if not isinstance(account, dict):
            account = {}
        out.append(_result(
            id=str(item.get("uuid") or item.get("shortUUID")
                   or item.get("id") or ""),
            title=item.get("name") or item.get("title") or "(senza titolo)",
            url=url,
            channel=(channel.get("displayName") or channel.get("name")
                     or account.get("displayName")
                     or account.get("name") or ""),
            channel_url=_abs_url(url, channel.get("url")
                                 or account.get("url")),
            duration=item.get("duration"), views=item.get("views"),
            thumbnail=_abs_url(url, item.get("thumbnailUrl")
                               or item.get("thumbnailPath")
                               or item.get("previewPath")),
            platform="peertube",
            upload_date=_iso_date(item.get("publishedAt")
                                  or item.get("originallyPublishedAt")
                                  or item.get("createdAt")),
            description=_strip_html(item.get("description")),
            embed_url=_abs_url(url, item.get("embedUrl")
                               or item.get("embedPath"))))
    return out


def parse_nasa(payload: dict) -> list[dict]:
    """Parsa images-api.nasa.gov/search (Collection+JSON).

    ``collection.items[].data[0]`` porta i metadati, ``links[]`` le
    anteprime; l'``href`` dell'item e' un collection.json (manifest dei
    file), non un video riproducibile, quindi non va in preview_url.
    La pagina pubblica dell'asset e' images.nasa.gov/details/<nasa_id>.
    """
    items = ((payload or {}).get("collection") or {}).get("items") or []
    out = []
    for item in items:
        if not isinstance(item, dict):
            continue
        data = item.get("data") or []
        meta = data[0] if data and isinstance(data[0], dict) else {}
        if meta.get("media_type") not in (None, "video"):
            continue
        nasa_id = str(meta.get("nasa_id") or "").strip()
        if not nasa_id:
            continue
        thumbnail = ""
        for link in item.get("links") or []:
            if not isinstance(link, dict):
                continue
            href = _abs_url("", link.get("href"))
            if href and (link.get("rel") == "preview"
                         or link.get("render") == "image"
                         or href.lower().split("?")[0].endswith(
                             (".jpg", ".jpeg", ".png"))):
                thumbnail = href
                break
        out.append(_result(
            id=nasa_id, title=meta.get("title") or nasa_id,
            url="https://images.nasa.gov/details/"
                + urllib.parse.quote(nasa_id, safe=""),
            channel=meta.get("center") or "NASA",
            thumbnail=thumbnail, platform="nasa",
            upload_date=_iso_date(meta.get("date_created")),
            description=_strip_html(meta.get("description")
                                    or meta.get("description_508"))))
    return out


def parse_loc(payload: dict) -> list[dict]:
    """Parsa loc.gov/film-and-videos/?fo=json (``results[]``).

    L'URL canonico sta in ``url`` o, nelle risposte piu' vecchie, in
    ``id``; descrizione e contributor possono essere str o list;
    ``image_url`` puo' essere protocol-relative. Un eventuale file
    .mp4 diretto in ``resources`` diventa preview_url.
    """
    out = []
    for item in (payload or {}).get("results") or []:
        if not isinstance(item, dict):
            continue
        url = _abs_url("https://www.loc.gov/",
                       item.get("url") or item.get("id"))
        if not url:
            continue
        inner = item.get("item") if isinstance(item.get("item"), dict) else {}
        preview = ""
        for res in item.get("resources") or []:
            candidates = [res] if isinstance(res, dict) else []
            if isinstance(res, dict):
                candidates += [f for f in res.get("files") or []
                               if isinstance(f, dict)]
            for cand in candidates:
                href = _abs_url(url, cand.get("url"))
                if href.lower().split("?")[0].endswith(".mp4"):
                    preview = href
                    break
            if preview:
                break
        out.append(_result(
            id=str(item.get("id") or url),
            title=_join_text(item.get("title")) or "(senza titolo)",
            url=url,
            channel=_join_text(item.get("contributor")
                               or inner.get("contributor")
                               or item.get("creator")
                               or inner.get("creator")),
            thumbnail=_abs_url(url, item.get("image_url")),
            platform="loc",
            upload_date=_iso_date(item.get("date") or inner.get("date")),
            description=_join_text(item.get("description")
                                   or inner.get("summary")),
            preview_url=preview))
    return out


def parse_openverse(payload):
    out=[]
    for i in (payload or {}).get("results") or []:
        url=i.get("foreign_landing_url") or i.get("url") or ""
        if not url: continue
        out.append(_result(id=str(i.get("id") or url),title=i.get("title") or "(senza titolo)",
          url=url,channel=i.get("creator") or "",duration=(i.get("duration") or 0)//1000 or None,
          platform="openverse",description=i.get("license") or ""))
    return out
def parse_europeana(payload):
    out=[]
    for i in (payload or {}).get("items") or []:
        url=i.get("guid") or ""
        if not url: continue
        out.append(_result(id=str(i.get("id") or url),title=_join_text(i.get("title")),
          url=url,channel=_join_text(i.get("dcCreator")),thumbnail=_join_text(i.get("edmPreview")),
          platform="europeana",description=_join_text(i.get("dcDescription"))))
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
    if site == "peertube":
        return ("https://sepiasearch.org/api/v1/search/videos?"
                f"search={q}&count={limit}&start=0&sort=-match"
                "&nsfw=false")
    if site == "nasa":
        return ("https://images-api.nasa.gov/search?"
                f"q={q}&media_type=video&page=1&page_size={limit}")
    if site == "openverse":
        return f"https://api.openverse.org/v1/audio/?q={q}&page_size={limit}"
    if site == "europeana":
        import os; key=os.environ.get("VTOOL_EUROPEANA_KEY","")
        if not key: raise ValueError("Europeana: imposta VTOOL_EUROPEANA_KEY")
        return ("https://api.europeana.eu/record/v2/search.json?wskey="+key+
                f"&query={q}&rows={limit}&media=true&type=VIDEO")
    if site == "loc":
        # loc.gov accetta c in {25, 50, 100, 150}: prendi il primo
        # valore che copre limit (search_all tronca comunque a limit).
        count = next(c for c in (25, 50, 100, 150) if c >= limit)
        return ("https://www.loc.gov/film-and-videos/?"
                f"q={q}&fo=json&at=results&c={count}")
    raise ValueError(f"provider senza API HTTP: {site}")


_PARSERS = {"dailymotion": parse_dailymotion, "archive": parse_archive,
            "commons": parse_commons, "peertube": parse_peertube,
            "nasa": parse_nasa, "loc": parse_loc,
            "openverse": parse_openverse, "europeana": parse_europeana}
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
    requested = sites or DEFAULT_SITES
    sites = []
    for raw in requested:
        site = str(raw).strip().lower()
        site = SITE_ALIASES.get(site, site)
        if site and site not in sites:  # alias/duplicati: una sola ricerca
            sites.append(site)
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
