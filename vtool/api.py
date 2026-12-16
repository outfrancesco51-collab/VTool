"""Backend API espanso di VTool (v2 + OpenAI-compatibile).

Route pure/testabili senza socket: ``dispatch(method, path, payload)``
restituisce (status, dict). La web UI le espone su HTTP locale.

- GET  /api/v2/health | /api/v2/tools | /api/v2/system | /api/v2/games
- POST /api/v2/tts/plan | /api/v2/subtitles | /api/v2/ai/chat
- GET  /v1/models  (OpenAI-compat: modelli locali configurati)
- POST /v1/chat/completions (proxy al server locale Strata/Ollama/
  llama.cpp se raggiungibile, altrimenti risposta RAG locale onesta)
"""
from __future__ import annotations

import os


def _models():
    from .integrations import ai_server_url, probe_server
    probe = probe_server(timeout=1.0)
    ids = probe.get("models") or [os.environ.get("VTOOL_AI_MODEL",
                                                 "vtool-local-rag")]
    return {"object": "list",
            "data": [{"id": m, "object": "model", "owned_by": "vtool"}
                     for m in ids],
            "server": ai_server_url(), "server_ok": probe["ok"]}


def _chat(payload: dict) -> dict:
    messages = payload.get("messages") or []
    question = ""
    for m in reversed(messages):
        if m.get("role") == "user":
            question = str(m.get("content") or "")
            break
    from .integrations import chat_completion, probe_server
    if probe_server(timeout=1.0)["ok"]:
        out = chat_completion(messages, payload.get("model", ""))
        if out.get("ok"):
            return {"id": "vtool-local", "object": "chat.completion",
                    "model": out.get("model") or payload.get("model"),
                    "choices": [{"index": 0, "message": {
                        "role": "assistant", "content": out["answer"]},
                        "finish_reason": "stop"}],
                    "usage": out.get("usage")}
    from .rag_chat import rag_answer
    ans = rag_answer(question, [], None)
    text = ans.get("answer") or (
        "Nessun server AI locale raggiungibile (Strata/Ollama/llama.cpp). "
        "Avvialo o imposta VTOOL_AI_SERVER; intanto rispondo con RAG "
        "locale sui risultati di ricerca.")
    return {"id": "vtool-rag", "object": "chat.completion",
            "model": "vtool-local-rag",
            "choices": [{"index": 0, "message": {
                "role": "assistant", "content": text},
                "finish_reason": "stop"}]}


def dispatch(method: str, path: str, payload: dict | None = None):
    payload = payload or {}
    method, path = method.upper(), path.split("?")[0].rstrip("/") or "/"
    try:
        if method == "GET" and path == "/v1/models":
            return 200, _models()
        if method == "POST" and path == "/v1/chat/completions":
            return 200, _chat(payload)
        if method == "GET" and path == "/api/v2/health":
            from . import __version__
            from .integrations import detect_integrations
            from .tts import backend_status
            return 200, {"ok": True, "version": __version__,
                         "tts": backend_status(),
                         "integrations": detect_integrations()}
        if method == "GET" and path == "/api/v2/system":
            from .computer_tools import disk_info, system_info, \
                top_processes
            return 200, {"system": system_info(), "disks": disk_info(),
                         "processes": top_processes()}
        if method == "GET" and path == "/api/v2/games":
            from .computer_tools import scan_game_library
            return 200, scan_game_library()
        if method == "GET" and path == "/api/v2/tools":
            return 200, {"tools": [
                "tts", "subtitles", "transcript", "chapters", "dedupe",
                "duplicates", "probe", "playlist", "system", "games",
                "benchmark", "ai-chat", "opencode-config", "qa"]}
        if method == "POST" and path == "/api/v2/tts/plan":
            from .tts import speech_plan
            return 200, speech_plan(payload.get("text", ""))
        if method == "POST" and path == "/api/v2/subtitles":
            from .tools_extra import convert_subtitles
            return 200, convert_subtitles(payload.get("text", ""),
                                          payload.get("format", "vtt"),
                                          int(payload.get("shift_ms") or 0))
        if method == "POST" and path == "/api/v2/ai/chat":
            return 200, _chat({"messages": [
                {"role": "user",
                 "content": payload.get("question", "")}],
                "model": payload.get("model", "")})
        if method == "POST" and path == "/api/v2/opencode-config":
            from .integrations import opencode_config
            return 200, opencode_config(
                payload.get("model", "qwen3-coder"))
        if method == "POST" and path == "/api/v2/search-ai":
            from .search_ai import ai_search
            return 200, ai_search(payload.get("query", ""),
                                  payload.get("provider", ""))
        if method == "GET" and path == "/api/v2/search-ai/status":
            from .search_ai import provider_status
            return 200, provider_status()
        if method == "POST" and path == "/api/v2/player/source":
            from .streaming import QUEUE, classify_source
            if payload.get("title"):
                return 200, QUEUE.add(payload["title"],
                                      payload.get("source", ""))
            return 200, classify_source(payload.get("source", ""))
        if method == "POST" and path == "/api/v2/player/control":
            from .streaming import QUEUE
            return 200, QUEUE.control(payload.get("action", ""),
                                      float(payload.get("value") or 0))
        if method == "POST" and path == "/api/v2/party/create":
            from .streaming import PARTY
            return 200, PARTY.create(payload.get("name", ""),
                                     payload.get("host", ""),
                                     payload.get("source", ""))
        if method == "POST" and path == "/api/v2/party/join":
            from .streaming import PARTY
            return 200, PARTY.join(payload.get("room", ""),
                                   payload.get("nickname", ""))
        if method == "POST" and path == "/api/v2/party/chat":
            from .streaming import PARTY
            return 200, PARTY.chat(payload.get("room", ""),
                                   payload.get("member_id", ""),
                                   payload.get("text", ""))
        if method == "POST" and path == "/api/v2/party/control":
            from .streaming import PARTY
            return 200, PARTY.control(payload.get("room", ""),
                                      payload.get("member_id", ""),
                                      payload.get("action", ""),
                                      float(payload.get("value") or 0))
        if method == "GET" and path.startswith("/api/v2/party/"):
            from .streaming import PARTY
            return 200, PARTY.get(path.rsplit("/", 1)[-1])
        if method == "POST" and path == "/api/v2/webrtc/register":
            from .streaming import SIGNALING
            return 200, SIGNALING.register(payload.get("room", ""),
                                           payload.get("nickname", ""))
        if method == "POST" and path == "/api/v2/webrtc/send":
            from .streaming import SIGNALING
            return 200, SIGNALING.send(payload.get("from", ""),
                                       payload.get("to", ""),
                                       payload.get("kind", ""),
                                       payload.get("payload") or {})
        if method == "POST" and path == "/api/v2/webrtc/poll":
            from .streaming import SIGNALING
            return 200, SIGNALING.poll(payload.get("peer_id", ""))
        if method == "POST" and path == "/api/v2/player/quality":
            from .streaming import select_quality
            return 200, select_quality(
                payload.get("preferred", "best"),
                int(payload.get("source_height") or 0),
                payload.get("variants"),
                float(payload.get("bandwidth_mbps") or 0))
        if method == "GET" and path == "/api/v2/themes":
            return 200, {"themes": [
                {"id": i, "name": n} for i, n in [
                    ("natale", "Natale"), ("halloween", "Halloween"),
                    ("inverno", "Inverno"), ("capodanno", "Capodanno"),
                    ("primavera", "Primavera"), ("estate", "Estate"),
                    ("autunno", "Autunno"), ("mono", "Mono B/N")]]}
        if method == "POST" and path == "/api/v2/music/import":
            from .music_player import LIBRARY
            return 200, LIBRARY.import_dirs(payload.get("dirs") or [])
        if method == "POST" and path == "/api/v2/music/search":
            from .music_player import LIBRARY
            return 200, {"tracks": LIBRARY.search(
                payload.get("query", ""))}
        if method == "POST" and path == "/api/v2/music/play":
            from .music_player import LIBRARY
            return 200, LIBRARY.play(payload.get("track_id", ""),
                                     payload.get("playlist", ""))
        if method == "POST" and path == "/api/v2/music/control":
            from .music_player import LIBRARY
            return 200, LIBRARY.control(payload.get("action", ""),
                                        payload.get("value", 0))
        if method == "GET" and path == "/api/v2/music/state":
            from .music_player import LIBRARY
            return 200, LIBRARY.state()
        return 404, {"error": f"route non trovata: {method} {path}"}
    except Exception as exc:
        return 500, {"error": f"{type(exc).__name__}: {exc}"[:300]}


__all__ = ["dispatch"]
