"""Player musicale offline tipo Spotify di VTool.

Libreria locale (scan cartelle audio dell'utente, metadati da nome
file/tag ID3 minimi), playlist, coda, shuffle/repeat, ricerca locale,
preferiti e cronologia. Download via yt-dlp SOLO per contenuti di cui
l'utente ha i diritti / licenze libere: VTool non aggira DRM ne'
paywall e ricorda la regola a ogni richiesta di download audio.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

AUDIO_EXT = (".mp3", ".flac", ".wav", ".ogg", ".m4a", ".opus", ".aac")
RIGHTS_NOTE = ("Scarica solo contenuti di cui hai i diritti o con "
               "licenza libera; rispetta termini e copyright.")


@dataclass
class Track:
    id: str
    title: str
    artist: str = ""
    album: str = ""
    path: str = ""
    duration_s: float = 0.0
    favorite: bool = False
    plays: int = 0


def _parse_name(path: Path) -> tuple[str, str]:
    stem = path.stem
    m = re.match(r"(.+?)\s*[-–—]\s*(.+)", stem)
    if m:
        return m.group(2).strip(), m.group(1).strip()
    return stem.replace("_", " ").strip(), ""


def scan_library(dirs) -> dict:
    tracks = []
    for raw in dirs or []:
        base = Path(raw).expanduser()
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and p.suffix.lower() in AUDIO_EXT:
                title, artist = _parse_name(p)
                tracks.append(Track(
                    id=hashlib.sha256(str(p).encode()).hexdigest()[:12],
                    title=title, artist=artist,
                    album=p.parent.name, path=str(p)))
    return {"ok": True, "tracks": [asdict(t) for t in tracks],
            "count": len(tracks),
            "artists": sorted({t.artist for t in tracks if t.artist})}


class MusicLibrary:
    """Libreria + playlist + coda di riproduzione (stato locale)."""

    def __init__(self, state_path: str | Path | None = None):
        self.state_path = Path(state_path).expanduser() if state_path \
            else Path.home() / ".vtool" / "music.json"
        self.tracks: dict[str, Track] = {}
        self.playlists: dict[str, list[str]] = {}
        self.queue: list[str] = []
        self.index = 0
        self.playing = False
        self.position_s = 0.0
        self.shuffle = False
        self.repeat = "off"        # off | all | one
        self.history: list[dict] = []
        self._load()

    def _load(self):
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        for t in data.get("tracks", []):
            self.tracks[t["id"]] = Track(**t)
        self.playlists = data.get("playlists", {})
        self.history = data.get("history", [])[-200:]

    def save(self):
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(
            {"tracks": [asdict(t) for t in self.tracks.values()],
             "playlists": self.playlists, "history": self.history},
            ensure_ascii=False, indent=2), encoding="utf-8")

    def import_dirs(self, dirs) -> dict:
        found = scan_library(dirs)
        for t in found["tracks"]:
            old = self.tracks.get(t["id"])
            if old:
                t["favorite"], t["plays"] = old.favorite, old.plays
            self.tracks[t["id"]] = Track(**t)
        self.save()
        return {"ok": True, "imported": found["count"],
                "library": len(self.tracks)}

    def search(self, query: str) -> list[dict]:
        q = query.lower()
        return [asdict(t) for t in self.tracks.values()
                if q in t.title.lower() or q in t.artist.lower()
                or q in t.album.lower()]

    def playlist(self, name: str, track_ids=None) -> dict:
        if track_ids is not None:
            self.playlists[name] = [i for i in track_ids
                                    if i in self.tracks]
            self.save()
        ids = self.playlists.get(name, [])
        return {"ok": True, "name": name,
                "tracks": [asdict(self.tracks[i]) for i in ids
                           if i in self.tracks]}

    def play(self, track_id: str = "", playlist: str = "") -> dict:
        if playlist:
            self.queue = list(self.playlists.get(playlist, []))
            self.index = 0
        elif track_id:
            if track_id not in self.tracks:
                return {"ok": False, "error": "brano non in libreria"}
            self.queue = [track_id]
            self.index = 0
        elif not self.queue:
            self.queue = list(self.tracks)
            self.index = 0
        if self.shuffle and len(self.queue) > 1:
            current = self.queue[self.index] if self.queue else None
            random.shuffle(self.queue)
            if current in self.queue:
                self.index = self.queue.index(current)
        self.playing = bool(self.queue)
        self.position_s = 0.0
        if self.playing:
            track = self.tracks[self.queue[self.index]]
            track.plays += 1
            self.history.append({"id": track.id, "title": track.title,
                                 "at": time.time()})
            self.save()
        return {"ok": self.playing, "state": self.state()}

    def control(self, action: str, value=0) -> dict:
        if action == "pause":
            self.playing = False
        elif action == "resume":
            self.playing = bool(self.queue)
        elif action == "seek":
            self.position_s = max(0.0, float(value))
        elif action == "next":
            if self.repeat == "one":
                self.position_s = 0.0
            elif self.index < len(self.queue) - 1:
                self.index += 1; self.position_s = 0.0
            elif self.repeat == "all" and self.queue:
                self.index = 0; self.position_s = 0.0
            else:
                self.playing = False
        elif action == "prev":
            self.index = max(0, self.index - 1); self.position_s = 0.0
        elif action == "shuffle":
            self.shuffle = bool(value)
        elif action == "repeat":
            self.repeat = value if value in ("off", "all", "one") \
                else "off"
        elif action == "favorite":
            track = self.tracks.get(str(value))
            if not track:
                return {"ok": False, "error": "brano sconosciuto"}
            track.favorite = not track.favorite
            self.save()
        else:
            return {"ok": False, "error": f"azione sconosciuta: {action}"}
        return {"ok": True, "state": self.state()}

    def state(self) -> dict:
        current = None
        if self.queue and self.index < len(self.queue):
            current = asdict(self.tracks[self.queue[self.index]])
        return {"playing": self.playing, "index": self.index,
                "position_s": self.position_s, "shuffle": self.shuffle,
                "repeat": self.repeat, "queue_len": len(self.queue),
                "current": current,
                "library": len(self.tracks),
                "playlists": list(self.playlists)}


def download_audio_plan(url: str, rights_confirmed: bool = False) -> dict:
    """Piano download audio yt-dlp, solo con conferma diritti."""
    if not rights_confirmed:
        return {"ok": False, "error": "conferma diritti richiesta",
                "note": RIGHTS_NOTE}
    return {"ok": True, "url": url, "format": "bestaudio/best",
            "postprocessor": "FFmpegExtractAudio mp3 192k",
            "note": RIGHTS_NOTE,
            "command_hint": "python -m vtool download <url> --audio"}


LIBRARY = MusicLibrary()

__all__ = ["Track", "scan_library", "MusicLibrary",
           "download_audio_plan", "LIBRARY", "RIGHTS_NOTE"]
