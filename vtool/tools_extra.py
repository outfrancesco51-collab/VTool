"""Tool avanzati extra di VTool (stdlib, offline, deterministici).

Sottotitoli SRT<->VTT, capitoli da timestamp, playlist M3U, dedup URL,
duplicati file per hash, nomi file sicuri, probe media via ffprobe
(opzionale), statistiche cronologia, pulizia trascrizioni.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import unicodedata
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

_TS = re.compile(r"(\d{1,2}):(\d{2}):(\d{2})[,.](\d{3})")
_TRACKING = {"utm_source", "utm_medium", "utm_campaign", "utm_term",
             "utm_content", "fbclid", "gclid", "si", "feature"}


def _ts_to_ms(h, m, s, ms):
    return ((int(h) * 60 + int(m)) * 60 + int(s)) * 1000 + int(ms)


def _ms_to_ts(ms: int, sep: str = ",") -> str:
    ms = max(0, int(ms)); h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000); s, milli = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{milli:03d}"


def parse_subtitles(text: str) -> list[dict]:
    """Parsa SRT o VTT in cue {start_ms,end_ms,text}."""
    cues, block = [], []
    def flush():
        if not block:
            return
        for i, line in enumerate(block):
            m = _TS.search(line)
            if m and "-->" in line:
                times = _TS.findall(line)
                if len(times) >= 2:
                    cues.append({
                        "start_ms": _ts_to_ms(*times[0]),
                        "end_ms": _ts_to_ms(*times[1]),
                        "text": "\n".join(block[i + 1:]).strip()})
                break
    for raw in str(text).replace("\r\n", "\n").split("\n"):
        if raw.strip() == "":
            flush(); block = []
        elif raw.strip() != "WEBVTT" and not raw.startswith("NOTE"):
            block.append(raw.rstrip())
    flush()
    return [c for c in cues if c["text"]]


def format_subtitles(cues: list[dict], fmt: str = "srt") -> str:
    fmt = fmt.lower()
    out = ["WEBVTT", ""] if fmt == "vtt" else []
    sep = "." if fmt == "vtt" else ","
    for i, c in enumerate(cues, 1):
        if fmt == "srt":
            out.append(str(i))
        out.append(f"{_ms_to_ts(c['start_ms'], sep)} --> "
                   f"{_ms_to_ts(c['end_ms'], sep)}")
        out += [c["text"], ""]
    return "\n".join(out).rstrip() + "\n"


def convert_subtitles(text: str, fmt: str = "vtt",
                      shift_ms: int = 0) -> dict:
    cues = parse_subtitles(text)
    for c in cues:
        c["start_ms"] = max(0, c["start_ms"] + shift_ms)
        c["end_ms"] = max(c["start_ms"] + 1, c["end_ms"] + shift_ms)
    return {"ok": bool(cues), "cues": len(cues), "format": fmt,
            "content": format_subtitles(cues, fmt)}


def clean_transcript(text: str) -> str:
    """Da SRT/VTT o testo grezzo a trascrizione pulita leggibile."""
    cues = parse_subtitles(text)
    raw = " ".join(c["text"].replace("\n", " ") for c in cues) \
        if cues else str(text)
    raw = re.sub(r"\[[^\]]*\]|\([^)]*\)", " ", raw)
    raw = re.sub(r"\s+", " ", raw).strip()
    raw = re.sub(r"\s+([,.!?;:])", r"\1", raw)
    return raw[:1].upper() + raw[1:] if raw else ""


def chapters_from_description(text: str) -> list[dict]:
    """Estrae capitoli 'MM:SS titolo' / 'H:MM:SS titolo' da descrizione."""
    out = []
    for line in str(text).splitlines():
        m = re.match(r"\s*(?:(\d+):)?(\d{1,2}):(\d{2})\s*[-–—]?\s*(.+)",
                     line)
        if m:
            h = int(m.group(1) or 0)
            out.append({"start_s": h * 3600 + int(m.group(2)) * 60
                        + int(m.group(3)), "title": m.group(4).strip()})
    return sorted(out, key=lambda c: c["start_s"])


def canonical_url(url: str) -> str:
    p = urlparse(str(url).strip())
    if not p.scheme:
        return str(url).strip()
    q = [(k, v) for k, v in parse_qsl(p.query)
         if k.lower() not in _TRACKING]
    return urlunparse((p.scheme.lower(), p.netloc.lower(), p.path,
                       "", urlencode(q), ""))


def dedupe_urls(urls) -> list[str]:
    seen, out = set(), []
    for u in urls:
        c = canonical_url(u)
        if c and c not in seen:
            seen.add(c); out.append(c)
    return out


def safe_filename(name: str, max_len: int = 120) -> str:
    n = unicodedata.normalize("NFKD", str(name))
    n = "".join(c for c in n if not unicodedata.combining(c))
    n = re.sub(r"[^\w .()\-]+", "_", n, flags=re.UNICODE)
    n = re.sub(r"\s+", " ", n).strip(" .")
    return (n[:max_len].strip(" ._") or "vtool-file")


def playlist_m3u(items: list[dict]) -> str:
    lines = ["#EXTM3U"]
    for it in items:
        dur = int(it.get("duration") or -1)
        title = it.get("title") or it.get("url") or "video"
        lines.append(f"#EXTINF:{dur},{title}")
        lines.append(it.get("url", ""))
    return "\n".join(lines) + "\n"


def find_duplicates(root: str | Path, min_bytes: int = 1) -> dict:
    """Duplicati esatti per SHA-256 (solo lettura, niente cancellazioni)."""
    root = Path(root).expanduser()
    by_hash: dict[str, list[str]] = {}
    total = 0
    if root.is_dir():
        for p in sorted(root.rglob("*")):
            if p.is_file() and p.stat().st_size >= min_bytes:
                total += 1
                h = hashlib.sha256(p.read_bytes()).hexdigest()
                by_hash.setdefault(h, []).append(str(p))
    groups = [v for v in by_hash.values() if len(v) > 1]
    wasted = sum(Path(p).stat().st_size for g in groups for p in g[1:])
    return {"ok": root.is_dir(), "files": total,
            "duplicate_groups": len(groups), "groups": groups,
            "wasted_bytes": wasted}


def media_probe(path: str | Path) -> dict:
    """ffprobe se presente; altrimenti metadati base onesti."""
    p = Path(path).expanduser()
    base = {"ok": p.exists(), "path": str(p),
            "bytes": p.stat().st_size if p.exists() else 0,
            "suffix": p.suffix.lower()}
    exe = shutil.which("ffprobe")
    if not exe or not p.exists():
        base["ffprobe"] = False
        return base
    proc = subprocess.run(
        [exe, "-v", "quiet", "-print_format", "json",
         "-show_format", "-show_streams", str(p)],
        capture_output=True, text=True, timeout=60)
    try:
        data = json.loads(proc.stdout or "{}")
    except ValueError:
        data = {}
    fmt = data.get("format", {})
    base.update({"ffprobe": True,
                 "duration_s": float(fmt.get("duration") or 0),
                 "bit_rate": int(fmt.get("bit_rate") or 0),
                 "streams": [{"codec": s.get("codec_name"),
                              "type": s.get("codec_type"),
                              "width": s.get("width"),
                              "height": s.get("height")}
                             for s in data.get("streams", [])]})
    return base


def history_stats(entries: list[dict]) -> dict:
    """Statistiche su cronologia/feedback [{event,channel,duration}]."""
    from collections import Counter
    events = Counter(e.get("event", "?") for e in entries)
    channels = Counter(e.get("channel", "") for e in entries
                       if e.get("channel"))
    watch = sum(float(e.get("watch_seconds") or 0) for e in entries)
    return {"entries": len(entries), "events": dict(events),
            "top_channels": channels.most_common(10),
            "watch_seconds": watch,
            "positive_ratio": round(
                sum(events[e] for e in ("like", "favorite", "download",
                                        "open")) / max(1, len(entries)), 3)}


__all__ = ["parse_subtitles", "format_subtitles", "convert_subtitles",
           "clean_transcript", "chapters_from_description",
           "canonical_url", "dedupe_urls", "safe_filename",
           "playlist_m3u", "find_duplicates", "media_probe",
           "history_stats"]
