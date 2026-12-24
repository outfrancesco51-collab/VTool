"""Watch-party rooms with human codes + PeerJS/WebRTC config.

Flow (no Docker, no port forwarding to configure):
1. Host clicks "Crea party" -> backend mints a code like ``K7QX-42MD``
   and the host's PeerJS id is ``vtool-<code>-host`` on the public
   PeerJS cloud signaling (0.peerjs.com).
2. Guests type the code -> they connect data+voice directly to the host
   peer (mesh via host relay for chat, WebRTC audio calls for voice,
   Discord-style). Media never touches the VTool backend.
3. LAN fallback: if the public signaling is unreachable, the same code
   works against a self-hosted PeerServer on the LAN
   (``npx peerjs --port 9000``) or the built-in backend chat relay
   below (polling), so the party still functions.

The registry here is the rendezvous/validation layer (code exists?
who is in? chat fallback history). Actual audio/video is peer-to-peer.
"""
from __future__ import annotations

import re
import secrets
import threading
import time

__all__ = ["PartyRegistry", "PARTIES", "normalize_code", "peer_id_for",
           "signaling_config"]

_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"  # no 0/O/1/I/L confusion
_CODE_RE = re.compile(r"^[A-Z2-9]{4}-[A-Z2-9]{4}$")


def normalize_code(code: str) -> str:
    raw = re.sub(r"[^A-Za-z0-9]", "", str(code or "")).upper()
    if len(raw) == 8:
        return f"{raw[:4]}-{raw[4:]}"
    return str(code or "").strip().upper()


def peer_id_for(code: str, role: str = "host", nickname: str = "") -> str:
    code = normalize_code(code).replace("-", "").lower()
    if role == "host":
        return f"vtool-{code}-host"
    nick = re.sub(r"[^a-z0-9]", "", (nickname or "guest").lower())[:16]
    return f"vtool-{code}-{nick}-{secrets.token_hex(2)}"


def signaling_config(code: str) -> dict:
    return {
        "code": normalize_code(code),
        "host_peer_id": peer_id_for(code, "host"),
        "peerjs": {"host": "0.peerjs.com", "port": 443, "path": "/",
                   "secure": True,
                   "note": "Signaling pubblico PeerJS: zero config, "
                           "nessun Docker. Audio/chat sono P2P WebRTC."},
        "lan_fallback": {
            "peer_server": "npx peerjs --port 9000 --key peerjs",
            "note": "Se il cloud PeerJS è irraggiungibile: avvia "
                    "PeerServer sul PC host in LAN e imposta host=<IP LAN> "
                    "port=9000 secure=false nella UI; oppure usa la chat "
                    "relay del backend (stesso codice)."},
        "ice_servers": [
            {"urls": "stun:stun.l.google.com:19302"},
            {"urls": "stun:global.stun.twilio.com:3478"}],
    }


class PartyRegistry:
    def __init__(self, ttl_s: float = 6 * 3600):
        self.ttl_s = ttl_s
        self._rooms: dict[str, dict] = {}
        self._lock = threading.Lock()

    def _mint_code(self) -> str:
        while True:
            raw = "".join(secrets.choice(_ALPHABET) for _ in range(8))
            code = f"{raw[:4]}-{raw[4:]}"
            if code not in self._rooms:
                return code

    def _prune(self) -> None:
        now = time.time()
        self._rooms = {c: r for c, r in self._rooms.items()
                       if now - r["created_at"] < self.ttl_s}

    def create(self, host: str = "Host", title: str = "") -> dict:
        with self._lock:
            self._prune()
            code = self._mint_code()
            room = {"code": code, "title": str(title or "VTool Party")[:80],
                    "host": str(host or "Host")[:40],
                    "created_at": time.time(),
                    "members": [{"nickname": str(host or "Host")[:40],
                                 "role": "host",
                                 "peer_id": peer_id_for(code, "host"),
                                 "joined_at": time.time()}],
                    "chat": [], "playback": {"action": "pause",
                                              "position_s": 0.0,
                                              "updated_at": time.time()}}
            self._rooms[code] = room
            return self._public(room)

    def join(self, code: str, nickname: str = "Guest") -> dict:
        code = normalize_code(code)
        with self._lock:
            self._prune()
            room = self._rooms.get(code)
            if not room:
                return {"ok": False,
                        "error": "Codice party non trovato o scaduto. "
                                 "Controlla il codice con l'host."}
            nick = str(nickname or "Guest")[:40]
            member = {"nickname": nick, "role": "guest",
                      "peer_id": peer_id_for(code, "guest", nick),
                      "joined_at": time.time()}
            room["members"] = [m for m in room["members"]
                               if m["nickname"] != nick] + [member]
            return {**self._public(room), "ok": True, "you": member}

    def chat(self, code: str, nickname: str, text: str) -> dict:
        code = normalize_code(code)
        with self._lock:
            room = self._rooms.get(code)
            if not room:
                return {"ok": False, "error": "Party non trovato."}
            msg = {"nickname": str(nickname or "Guest")[:40],
                   "text": str(text or "")[:500], "ts": time.time()}
            if msg["text"]:
                room["chat"] = (room["chat"] + [msg])[-200:]
            return {"ok": True, "chat": room["chat"]}

    def control(self, code: str, action: str,
                position_s: float = 0.0) -> dict:
        code = normalize_code(code)
        with self._lock:
            room = self._rooms.get(code)
            if not room:
                return {"ok": False, "error": "Party non trovato."}
            if action in ("play", "pause", "seek"):
                room["playback"] = {"action": action,
                                    "position_s": float(position_s or 0),
                                    "updated_at": time.time()}
            return {"ok": True, "playback": room["playback"]}

    def get(self, code: str) -> dict:
        code = normalize_code(code)
        with self._lock:
            self._prune()
            room = self._rooms.get(code)
            if not room:
                return {"ok": False, "error": "Party non trovato o scaduto."}
            return {**self._public(room), "ok": True}

    @staticmethod
    def _public(room: dict) -> dict:
        return {"ok": True, "code": room["code"], "title": room["title"],
                "host": room["host"], "members": room["members"],
                "chat": room["chat"][-50:], "playback": room["playback"],
                "signaling": signaling_config(room["code"])}


PARTIES = PartyRegistry()
