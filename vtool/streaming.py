"""Streaming player + watch-party + WebRTC signaling di VTool.

Solo contenuti legali/dell'utente: file locali, URL diretti forniti
dall'utente, stream HLS/DASH pubblici o embed ufficiali (YouTube
nocookie). Nessuna fonte pirata, nessun bypass DRM/paywall.

- Player: sorgenti validate, playlist, sottotitoli, resume position.
- Watch-party: stanze locali con chat, sync play/pause/seek (stato
  condiviso in memoria + eventi), partecipanti anonimi.
- WebRTC: signaling locale (offer/answer/ICE relay in memoria) per
  comunicazione peer-to-peer tra browser sulla stessa rete/app;
  media mai transitata dal server VTool.
"""
from __future__ import annotations

import hashlib
import re
import secrets
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import urlparse

_ALLOWED_EXT = (".mp4", ".webm", ".mkv", ".mov", ".m3u8", ".mpd",
                ".mp3", ".wav", ".ogg")
_YT_RE = re.compile(r"(?:youtube\.com/watch\?v=|youtu\.be/)([\w-]{6,})")


def classify_source(source: str) -> dict:
    """Classifica e valida una sorgente player (legale/utente)."""
    s = str(source or "").strip()
    if not s:
        return {"ok": False, "error": "sorgente vuota"}
    m = _YT_RE.search(s)
    if m:
        return {"ok": True, "kind": "youtube-embed",
                "embed_url": f"https://www.youtube-nocookie.com/embed/"
                             f"{m.group(1)}",
                "url": s, "note": "embed ufficiale YouTube nocookie"}
    p = urlparse(s)
    if p.scheme in ("http", "https"):
        ext = Path(p.path).suffix.lower()
        kind = ("hls" if ext == ".m3u8" else "dash" if ext == ".mpd"
                else "direct" if ext in _ALLOWED_EXT else "web")
        return {"ok": kind != "web", "kind": kind, "url": s,
                "error": None if kind != "web" else
                "URL non diretto: usa file/HLS/DASH/embed ufficiale",
                "note": "contenuto fornito dall'utente; rispetta "
                        "diritti e termini della fonte"}
    path = Path(s).expanduser()
    if path.exists() and path.suffix.lower() in _ALLOWED_EXT:
        return {"ok": True, "kind": "local-file", "url": str(path),
                "bytes": path.stat().st_size,
                "note": "file locale dell'utente"}
    return {"ok": False, "error": f"sorgente non valida: {s[:120]}"}


@dataclass
class PlaylistItem:
    title: str
    source: str
    kind: str = ""
    duration_s: float = 0.0
    subtitles: str = ""

    def validate(self):
        c = classify_source(self.source)
        self.kind = c.get("kind", "")
        return c


class PlayerQueue:
    """Coda player con resume position persistibile in dict."""

    def __init__(self):
        self.items: list[PlaylistItem] = []
        self.index = 0
        self.position_s = 0.0
        self.playing = False
        self.rate = 1.0

    def add(self, title: str, source: str, **kw) -> dict:
        item = PlaylistItem(title=title or source, source=source, **kw)
        check = item.validate()
        if check["ok"]:
            self.items.append(item)
        return {"ok": check["ok"], "item": asdict(item), "check": check,
                "queue_len": len(self.items)}

    def control(self, action: str, value: float = 0.0) -> dict:
        if action == "play":
            self.playing = True
        elif action == "pause":
            self.playing = False
        elif action == "seek":
            self.position_s = max(0.0, float(value))
        elif action == "next" and self.index < len(self.items) - 1:
            self.index += 1; self.position_s = 0.0
        elif action == "prev" and self.index > 0:
            self.index -= 1; self.position_s = 0.0
        elif action == "rate":
            self.rate = max(0.25, min(3.0, float(value)))
        else:
            return {"ok": False, "error": f"azione sconosciuta: {action}"}
        return {"ok": True, "state": self.state()}

    def state(self) -> dict:
        current = asdict(self.items[self.index]) if self.items else None
        return {"index": self.index, "position_s": self.position_s,
                "playing": self.playing, "rate": self.rate,
                "current": current, "queue_len": len(self.items)}


# ------------------------------------------------------------- watch-party
@dataclass
class PartyRoom:
    id: str
    name: str
    host: str
    source: dict = field(default_factory=dict)
    members: dict = field(default_factory=dict)   # id -> nickname
    chat: list = field(default_factory=list)
    playback: dict = field(default_factory=lambda: {
        "playing": False, "position_s": 0.0, "rate": 1.0,
        "updated_at": time.time()})
    created_at: float = field(default_factory=time.time)

    def sync_position(self) -> float:
        pos = self.playback["position_s"]
        if self.playback["playing"]:
            pos += (time.time() - self.playback["updated_at"]) \
                * self.playback["rate"]
        return round(pos, 2)

    def public(self) -> dict:
        return {"id": self.id, "name": self.name, "host": self.host,
                "source": self.source,
                "members": list(self.members.values()),
                "member_count": len(self.members),
                "chat": self.chat[-100:],
                "playback": {**self.playback,
                             "position_s": self.sync_position()}}


class WatchParty:
    """Stanze watch-party locali: chat + sync, nessun account richiesto."""

    def __init__(self, max_rooms: int = 64, max_chat: int = 500):
        self.rooms: dict[str, PartyRoom] = {}
        self.max_rooms = max_rooms
        self.max_chat = max_chat

    def create(self, name: str, host: str, source: str = "") -> dict:
        if len(self.rooms) >= self.max_rooms:
            return {"ok": False, "error": "troppe stanze attive"}
        check = classify_source(source) if source else {"ok": True}
        if source and not check["ok"]:
            return {"ok": False, "error": check.get("error")}
        room_id = secrets.token_hex(4)
        room = PartyRoom(id=room_id, name=name or "Watch party",
                         host=host or "host", source=check)
        self.rooms[room_id] = room
        member = self.join(room_id, host or "host")
        return {"ok": True, "room": room.public(),
                "member_id": member.get("member_id")}

    def join(self, room_id: str, nickname: str) -> dict:
        room = self.rooms.get(room_id)
        if not room:
            return {"ok": False, "error": "stanza non trovata"}
        member_id = secrets.token_hex(6)
        room.members[member_id] = (nickname or "ospite")[:40]
        self._chat(room, "sistema",
                   f"{room.members[member_id]} è entrato/a")
        return {"ok": True, "member_id": member_id,
                "room": room.public()}

    def _chat(self, room, author, text):
        room.chat.append({"author": author, "text": str(text)[:1000],
                          "at": time.time()})
        room.chat = room.chat[-self.max_chat:]

    def chat(self, room_id: str, member_id: str, text: str) -> dict:
        room = self.rooms.get(room_id)
        if not room or member_id not in room.members:
            return {"ok": False, "error": "stanza/membro non valido"}
        if not str(text).strip():
            return {"ok": False, "error": "messaggio vuoto"}
        self._chat(room, room.members[member_id], text)
        return {"ok": True, "chat": room.chat[-50:]}

    def control(self, room_id: str, member_id: str, action: str,
                value: float = 0.0) -> dict:
        room = self.rooms.get(room_id)
        if not room or member_id not in room.members:
            return {"ok": False, "error": "stanza/membro non valido"}
        pb = room.playback
        pb["position_s"] = room.sync_position()
        pb["updated_at"] = time.time()
        if action == "play":
            pb["playing"] = True
        elif action == "pause":
            pb["playing"] = False
        elif action == "seek":
            pb["position_s"] = max(0.0, float(value))
        elif action == "rate":
            pb["rate"] = max(0.25, min(3.0, float(value)))
        elif action == "source":
            check = classify_source(str(value)) if False else None
            return {"ok": False, "error": "usa create con source"}
        else:
            return {"ok": False, "error": f"azione sconosciuta: {action}"}
        self._chat(room, "sistema",
                   f"{room.members[member_id]}: {action}")
        return {"ok": True, "room": room.public()}

    def get(self, room_id: str) -> dict:
        room = self.rooms.get(room_id)
        return {"ok": bool(room),
                "room": room.public() if room else None}


# ------------------------------------------------------------------ WebRTC
class WebRTCSignaling:
    """Relay signaling WebRTC in memoria (offer/answer/ICE).

    I media viaggiano peer-to-peer tra browser; VTool scambia solo
    messaggi di signaling tra peer della stessa stanza.
    """

    def __init__(self):
        self.peers: dict[str, dict] = {}     # peer_id -> {room, nick}
        self.inbox: dict[str, list] = {}

    def register(self, room_id: str, nickname: str) -> dict:
        peer_id = secrets.token_hex(6)
        self.peers[peer_id] = {"room": room_id, "nick": nickname[:40]}
        self.inbox[peer_id] = []
        others = [{"peer_id": pid, "nick": p["nick"]}
                  for pid, p in self.peers.items()
                  if p["room"] == room_id and pid != peer_id]
        return {"ok": True, "peer_id": peer_id, "peers": others,
                "ice_servers": [{"urls": "stun:stun.l.google.com:19302"}],
                "note": "STUN pubblico configurabile; per NAT difficili "
                        "serve TURN dell'utente"}

    def send(self, from_peer: str, to_peer: str, kind: str,
             payload: dict) -> dict:
        if kind not in ("offer", "answer", "ice", "bye"):
            return {"ok": False, "error": f"kind non valido: {kind}"}
        if from_peer not in self.peers or to_peer not in self.peers:
            return {"ok": False, "error": "peer sconosciuto"}
        if self.peers[from_peer]["room"] != self.peers[to_peer]["room"]:
            return {"ok": False, "error": "peer in stanze diverse"}
        self.inbox[to_peer].append(
            {"from": from_peer, "kind": kind, "payload": payload,
             "at": time.time()})
        return {"ok": True, "queued": len(self.inbox[to_peer])}

    def poll(self, peer_id: str) -> dict:
        if peer_id not in self.peers:
            return {"ok": False, "error": "peer sconosciuto"}
        msgs, self.inbox[peer_id] = self.inbox[peer_id], []
        return {"ok": True, "messages": msgs}


PARTY = WatchParty()
SIGNALING = WebRTCSignaling()
QUEUE = PlayerQueue()

__all__ = ["classify_source", "PlaylistItem", "PlayerQueue",
           "WatchParty", "WebRTCSignaling", "PARTY", "SIGNALING", "QUEUE"]


# ---------------------------------------------------------- qualita / 8K
QUALITY_LADDER = [("4320p", 7680, 4320), ("2160p", 3840, 2160),
                  ("1440p", 2560, 1440), ("1080p", 1920, 1080),
                  ("720p", 1280, 720), ("480p", 854, 480),
                  ("360p", 640, 360)]


def quality_ladder(source_height: int = 0, source_width: int = 0,
                   variants=None) -> dict:
    """Scale qualita oneste: 8K solo se la sorgente lo offre davvero.

    ``variants``: altezze disponibili (es. da HLS master playlist).
    Nessun upscale spacciato per 8K nativo.
    """
    heights = sorted({int(v) for v in (variants or []) if int(v) > 0},
                     reverse=True)
    if not heights and source_height:
        heights = [h for _, _, h in QUALITY_LADDER if h <= source_height]
    options = []
    for label, w, h in QUALITY_LADDER:
        if h in heights:
            options.append({"label": label, "width": w, "height": h,
                            "is_8k": h >= 4320, "native": True})
    max_h = max(heights) if heights else 0
    return {"ok": bool(options), "options": options,
            "max_height": max_h, "has_8k": max_h >= 4320,
            "note": "8K disponibile solo se la sorgente offre 4320p; "
                    "VTool non fa upscale spacciato per nativo"}


def select_quality(preferred: str, source_height: int = 0,
                   variants=None, bandwidth_mbps: float = 0) -> dict:
    ladder = quality_ladder(source_height, variants=variants)
    if not ladder["options"]:
        return {"ok": False, "error": "nessuna variante nota",
                "ladder": ladder}
    # Bitrate indicativi: 8K richiede rete molto veloce.
    need = {4320: 80, 2160: 35, 1440: 16, 1080: 8, 720: 5, 480: 2.5,
            360: 1.2}
    options = ladder["options"]
    if preferred in ("best", "8k", "4320", "4320p"):
        chosen = options[0]
    else:
        want = int(str(preferred).rstrip("p") or 1080)
        chosen = min(options, key=lambda o: abs(o["height"] - want))
    if bandwidth_mbps:
        affordable = [o for o in options
                      if need.get(o["height"], 8) <= bandwidth_mbps]
        if affordable and chosen not in affordable:
            chosen = affordable[0]
    return {"ok": True, "chosen": chosen, "ladder": ladder,
            "bandwidth_needed_mbps_est": need.get(chosen["height"])}
