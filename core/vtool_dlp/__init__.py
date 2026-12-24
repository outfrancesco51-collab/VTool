"""vtool_dlp — advanced yt-dlp wrapper/plugin layer for VTool core.

We do NOT vendor/clone the yt-dlp repository (huge, fast-moving, would
rot inside this repo). Instead this module wraps the installed
``yt_dlp`` package (Unlicense; see ``scripts/vendor_ytdlp.py`` for the
optional pinned submodule/pip route with license preserved) and adds:

- **Extractor registry**: enumerate/search installed extractors, map a
  URL to its extractor, group search-capable engines.
- **Extended search**: multi-engine fan-out (ytsearch/scsearch/…),
  query variants, dedup + score merge, per-engine error isolation.
- **Disk cache**: TTL JSON cache keyed by (engine, query, limit) under
  ``~/.vtool/cache/dlp`` (configurable), atomic writes.
- **Retry**: exponential backoff with jitter on transient failures.
- **Format scoring**: rank formats by resolution/fps/codec/bitrate/
  filesize with user preferences (max height, audio-only, codec bias),
  explainable per-format breakdown; verified-quality selection that
  never claims 8K the source does not really offer.
- **Download options builder**: safe defaults, output template,
  rate limit, archive file; rights reminder attached to every plan.

Everything degrades honestly when yt_dlp is not installed: registry
returns the built-in engine table, search raises a clear error.
Download only content you have rights to; no DRM/paywall bypass.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import time
from pathlib import Path
from urllib.parse import urlparse

__all__ = ["SEARCH_ENGINES", "extractor_registry", "extractor_for_url",
           "DlpCache", "retry_call", "score_format", "rank_formats",
           "select_format", "extended_search", "download_plan",
           "ytdlp_available"]

SEARCH_ENGINES = {
    "youtube": "ytsearch", "soundcloud": "scsearch",
    "dailymotion": "dmsearch", "vimeo": "vimeosearch",
    "twitch": "twitch:search", "bilibili": "bilisearch",
    "niconico": "nicosearch", "peertube": None,  # via public API layer
}
RIGHTS_NOTE = ("Scarica solo contenuti di cui hai i diritti o con "
               "licenza libera; rispetta termini e copyright. "
               "Nessun bypass DRM/paywall.")


def ytdlp_available() -> dict:
    try:
        import yt_dlp
        return {"available": True,
                "version": yt_dlp.version.__version__}
    except Exception as exc:
        return {"available": False, "version": None,
                "error": f"{type(exc).__name__}: {exc}",
                "install": "pip install -U yt-dlp  # oppure "
                           "python scripts/vendor_ytdlp.py --pip"}


def extractor_registry(search: str = "") -> dict:
    """Installed extractors (name, working, search-capable) or fallback."""
    info = ytdlp_available()
    extractors = []
    if info["available"]:
        try:
            from yt_dlp.extractor import gen_extractors
            for cls in gen_extractors():
                name = getattr(cls, "IE_NAME", "") or cls.__name__
                extractors.append({
                    "name": name,
                    "working": bool(getattr(cls, "_WORKING", True)),
                    "search": "search" in name.lower()
                    or name in SEARCH_ENGINES.values()})
        except Exception as exc:
            info = {**info, "registry_error": str(exc)}
    if not extractors:
        extractors = [{"name": prefix or name, "working": None,
                       "search": True, "engine": name}
                      for name, prefix in SEARCH_ENGINES.items()]
    if search:
        q = search.lower()
        extractors = [e for e in extractors if q in e["name"].lower()]
    return {**info, "count": len(extractors),
            "search_engines": {k: v for k, v in SEARCH_ENGINES.items()
                               if v},
            "extractors": sorted(extractors, key=lambda e: e["name"])}


def extractor_for_url(url: str) -> dict:
    host = (urlparse(url or "").netloc or "").lower().removeprefix("www.")
    known = {"youtube.com": "youtube", "youtu.be": "youtube",
             "soundcloud.com": "soundcloud",
             "dailymotion.com": "dailymotion", "vimeo.com": "vimeo",
             "twitch.tv": "twitch", "tiktok.com": "tiktok",
             "archive.org": "archive", "commons.wikimedia.org": "commons"}
    for domain, name in known.items():
        if host == domain or host.endswith("." + domain):
            return {"url": url, "host": host, "extractor": name,
                    "search_prefix": SEARCH_ENGINES.get(name)}
    return {"url": url, "host": host, "extractor": "generic",
            "search_prefix": None,
            "note": "yt-dlp generic extractor: centinaia di siti via URL "
                    "diretto se yt_dlp è installato."}


class DlpCache:
    """TTL JSON disk cache, atomic replace, size-bounded pruning."""

    def __init__(self, cache_dir: str | Path | None = None,
                 ttl_s: float = 6 * 3600, max_entries: int = 512):
        self.dir = Path(cache_dir).expanduser() if cache_dir else \
            Path.home() / ".vtool" / "cache" / "dlp"
        self.ttl_s, self.max_entries = float(ttl_s), int(max_entries)

    def _path(self, key: str) -> Path:
        digest = hashlib.sha256(key.encode()).hexdigest()[:32]
        return self.dir / f"{digest}.json"

    def get(self, key: str):
        path = self._path(key)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if time.time() - float(data.get("ts", 0)) <= self.ttl_s:
                return data.get("value")
        except (OSError, ValueError, TypeError):
            pass
        return None

    def put(self, key: str, value) -> None:
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            path = self._path(key)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"ts": time.time(), "key": key,
                                       "value": value},
                                      ensure_ascii=False),
                           encoding="utf-8")
            os.replace(tmp, path)
            entries = sorted(self.dir.glob("*.json"),
                             key=lambda p: p.stat().st_mtime)
            for old in entries[:-self.max_entries] \
                    if len(entries) > self.max_entries else []:
                old.unlink(missing_ok=True)
        except OSError:
            pass  # cache is best-effort, never fatal


def retry_call(fn, attempts: int = 3, base_delay: float = 0.6,
               max_delay: float = 8.0, sleep=time.sleep,
               rng: random.Random | None = None):
    """Exponential backoff + jitter; re-raises the last error."""
    rng = rng or random.Random()
    last = None
    for attempt in range(max(1, int(attempts))):
        try:
            return fn()
        except Exception as exc:  # transient network/extractor errors
            last = exc
            if attempt + 1 < attempts:
                delay = min(max_delay, base_delay * (2 ** attempt))
                sleep(delay * (0.75 + 0.5 * rng.random()))
    raise last


_CODEC_BONUS = {"av01": 0.10, "vp9": 0.08, "vp09": 0.08, "h264": 0.05,
                "avc1": 0.05, "h265": 0.07, "hevc": 0.07,
                "opus": 0.06, "aac": 0.04, "mp4a": 0.04}


def score_format(fmt: dict, max_height: int | None = None,
                 audio_only: bool = False,
                 prefer_codec: str | None = None) -> dict:
    """Explainable 0..1 format score (resolution/fps/codec/bitrate/size)."""
    height = float(fmt.get("height") or 0)
    fps = float(fmt.get("fps") or 0)
    tbr = float(fmt.get("tbr") or fmt.get("abr") or 0)
    vcodec = str(fmt.get("vcodec") or "").lower()
    acodec = str(fmt.get("acodec") or "").lower()
    has_video = vcodec not in ("", "none")
    has_audio = acodec not in ("", "none")
    parts = {}
    parts["resolution"] = min(1.0, math.log2(max(height, 1) / 144 + 1)
                              / math.log2(4320 / 144 + 1)) if height else 0.0
    parts["fps"] = min(1.0, fps / 60.0)
    parts["bitrate"] = min(1.0, math.log10(tbr + 1) / 4.0) if tbr else 0.0
    codec_key = next((k for k in _CODEC_BONUS
                      if k in vcodec or k in acodec), None)
    parts["codec"] = _CODEC_BONUS.get(codec_key, 0.0) * 5  # -> 0..0.5
    if prefer_codec and prefer_codec.lower() in (vcodec + acodec):
        parts["codec"] += 0.25
    size = float(fmt.get("filesize") or fmt.get("filesize_approx") or 0)
    parts["size_efficiency"] = (1.0 - min(1.0, size / 4e9)) * 0.3 \
        if size else 0.15
    if audio_only:
        score = (0.55 * parts["bitrate"] + 0.30 * parts["codec"]
                 + 0.15 * parts["size_efficiency"]) if has_audio else 0.0
        if has_video:
            score *= 0.4
    else:
        score = (0.52 * parts["resolution"] + 0.14 * parts["fps"]
                 + 0.16 * parts["bitrate"] + 0.10 * parts["codec"]
                 + 0.08 * parts["size_efficiency"])
        if has_video and not has_audio:
            score *= 0.92  # needs merge with audio stream
        if max_height and height > max_height:
            score *= max(0.05, max_height / height)
    return {"format_id": fmt.get("format_id"), "score": round(
        max(0.0, min(1.0, score)), 4),
            "parts": {k: round(v, 4) for k, v in parts.items()},
            "height": int(height) or None, "fps": fps or None,
            "vcodec": vcodec or None, "acodec": acodec or None,
            "ext": fmt.get("ext"), "tbr": tbr or None}


def rank_formats(formats: list[dict], **prefs) -> list[dict]:
    scored = [{**score_format(f, **prefs), "format": f}
              for f in (formats or [])]
    return sorted(scored, key=lambda s: -s["score"])


def select_format(formats: list[dict], quality: str = "best",
                  audio_only: bool = False) -> dict:
    """Pick a format; report the *real* height (no fake 8K claims)."""
    max_height = None
    if quality not in ("best", "audio"):
        try:
            max_height = int(re.sub(r"\D", "", str(quality)) or 0) or None
        except ValueError:
            max_height = None
    ranked = rank_formats(formats, max_height=max_height,
                          audio_only=audio_only or quality == "audio")
    if not ranked:
        return {"ok": False, "error": "nessun formato disponibile"}
    best = ranked[0]
    real_h = best["height"] or 0
    return {"ok": True, "chosen": best, "alternatives": ranked[1:6],
            "requested_quality": quality, "real_height": real_h,
            "is_8k_verified": real_h >= 4320,
            "note": ("8K verificato dal formato reale." if real_h >= 4320
                     else f"Qualità reale {real_h}p: nessuna promessa "
                          "8K/upscale silenzioso.")}


def _search_one(engine: str, query: str, limit: int) -> list[dict]:
    import yt_dlp
    prefix = SEARCH_ENGINES[engine]
    opts = {"quiet": True, "no_warnings": True, "extract_flat": True,
            "skip_download": True, "socket_timeout": 20,
            "retries": 2, "extractor_retries": 2}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(f"{prefix}{limit}:{query}",
                                download=False)
    out = []
    for entry in (info or {}).get("entries") or []:
        if not entry:
            continue
        out.append({
            "id": str(entry.get("id") or ""), "title": entry.get("title")
            or "", "url": entry.get("url") or entry.get("webpage_url")
            or "", "channel": entry.get("channel")
            or entry.get("uploader") or "",
            "duration": entry.get("duration"),
            "views": entry.get("view_count"),
            "thumbnail": entry.get("thumbnail") or "",
            "platform": engine, "upload_date": entry.get("upload_date")
            or ""})
    return out


def extended_search(query: str, engines: list[str] | None = None,
                    limit_per_engine: int = 12, use_cache: bool = True,
                    cache: DlpCache | None = None,
                    search_fn=None) -> dict:
    """Fan-out search across yt-dlp search engines with cache+retry.

    ``search_fn(engine, query, limit)`` is injectable for offline tests.
    Per-engine failures are isolated and reported, never fatal.
    """
    chosen = [e for e in (engines or ["youtube", "soundcloud",
                                      "dailymotion"])
              if SEARCH_ENGINES.get(e)]
    cache = cache or DlpCache()
    results, errors, cached = [], {}, []
    for engine in chosen:
        key = f"{engine}|{query.strip().lower()}|{limit_per_engine}"
        hit = cache.get(key) if use_cache else None
        if hit is not None:
            results += hit
            cached.append(engine)
            continue
        try:
            found = retry_call(
                lambda e=engine: (search_fn or _search_one)(
                    e, query, limit_per_engine), attempts=3)
            results += found
            if use_cache:
                cache.put(key, found)
        except Exception as exc:
            errors[engine] = f"{type(exc).__name__}: {exc}"[:240]
    # Dedup by canonical-ish URL/id, keep first (engine order = priority).
    seen, deduped = set(), []
    for item in results:
        key = re.sub(r"[?&](utm_[^=]+|si|feature)=[^&]*", "",
                     str(item.get("url") or item.get("id") or ""))
        if key and key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return {"query": query, "engines": chosen, "results": deduped,
            "errors": errors, "cached_engines": cached,
            "ytdlp": ytdlp_available()}


def download_plan(url: str, quality: str = "best",
                  out_dir: str = "downloads",
                  rights_confirmed: bool = False,
                  rate_limit: str | None = None) -> dict:
    """yt-dlp options plan; execution stays in core.download()."""
    if not rights_confirmed:
        return {"ok": False, "error": "conferma diritti richiesta",
                "note": RIGHTS_NOTE, "extractor": extractor_for_url(url)}
    fmt = ("bestaudio/best" if quality == "audio" else
           f"bestvideo[height<={quality}]+bestaudio/best[height<={quality}]"
           if str(quality).isdigit() else
           "bestvideo+bestaudio/best")
    return {"ok": True, "url": url, "extractor": extractor_for_url(url),
            "format": fmt, "note": RIGHTS_NOTE,
            "ydl_opts": {
                "outtmpl": f"{out_dir}/%(title).120s [%(id)s].%(ext)s",
                "format": fmt, "merge_output_format": "mp4",
                "noplaylist": True, "retries": 5,
                "fragment_retries": 5, "concurrent_fragment_downloads": 4,
                "ratelimit": rate_limit,
                "download_archive": f"{out_dir}/.vtool-archive.txt",
                "writethumbnail": True, "writeinfojson": False,
                "postprocessors": ([{"key": "FFmpegExtractAudio",
                                     "preferredcodec": "mp3",
                                     "preferredquality": "192"}]
                                   if quality == "audio" else [])}}
