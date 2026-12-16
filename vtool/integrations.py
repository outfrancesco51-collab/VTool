"""Integrazioni configurabili: Strata, OpenCode, server locali OpenAI-compat.

Verificato sul web (dic 2026): Strata (Niko1221/Strata, MIT) espone un
server locale OpenAI/Anthropic-compatibile, default 127.0.0.1:8080 con
/v1/chat/completions; OpenCode (anomalyco/opencode, MIT) si configura
con opencode.json, modelli "provider/model", provider locali via
baseURL OpenAI-compatibile (Ollama/llama.cpp/Strata).

VTool non scarica ne' installa nulla: rileva binari/server se presenti,
genera config e parla HTTP solo verso endpoint configurati dall'utente
(env VTOOL_AI_SERVER / VTOOL_STRATA_URL / VTOOL_OPENCODE_BIN).
"""
from __future__ import annotations

import json
import os
import shutil
import urllib.request


def ai_server_url() -> str:
    return (os.environ.get("VTOOL_AI_SERVER")
            or os.environ.get("VTOOL_STRATA_URL")
            or "http://127.0.0.1:8080/v1").rstrip("/")


def detect_integrations() -> dict:
    return {
        "strata": {"bin": shutil.which(os.environ.get(
            "VTOOL_STRATA_BIN", "strata")),
            "server": ai_server_url(),
            "repo": "https://github.com/Niko1221/Strata",
            "note": "motore locale MIT, API OpenAI-compat 127.0.0.1:8080"},
        "opencode": {"bin": shutil.which(os.environ.get(
            "VTOOL_OPENCODE_BIN", "opencode")),
            "repo": "https://github.com/anomalyco/opencode",
            "note": "coding agent MIT, config opencode.json"},
        "ollama": {"bin": shutil.which("ollama"),
                   "server": "http://127.0.0.1:11434/v1"},
        "llama_cpp": {"bin": shutil.which("llama-server")},
        "piper": {"bin": shutil.which(os.environ.get(
            "VTOOL_PIPER_BIN", "piper"))},
    }


def probe_server(url: str | None = None, timeout: float = 2.0) -> dict:
    """GET /models sul server locale configurato (niente rete esterna)."""
    base = (url or ai_server_url()).rstrip("/")
    try:
        with urllib.request.urlopen(base + "/models", timeout=timeout) as r:
            data = json.loads(r.read() or b"{}")
        models = [m.get("id") for m in data.get("data", [])]
        return {"ok": True, "url": base, "models": models}
    except Exception as exc:
        return {"ok": False, "url": base,
                "error": f"{type(exc).__name__}: {exc}"[:200],
                "hint": "avvia Strata/Ollama/llama.cpp o imposta "
                        "VTOOL_AI_SERVER"}


def chat_completion(messages: list[dict], model: str = "",
                    url: str | None = None, timeout: float = 120.0,
                    temperature: float = 0.7) -> dict:
    """Chat verso server locale OpenAI-compat (Strata/Ollama/llama.cpp)."""
    base = (url or ai_server_url()).rstrip("/")
    payload = {"model": model or os.environ.get("VTOOL_AI_MODEL", "local"),
               "messages": messages, "temperature": temperature}
    req = urllib.request.Request(
        base + "/chat/completions", method="POST",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read() or b"{}")
        text = (data.get("choices") or [{}])[0].get(
            "message", {}).get("content", "")
        return {"ok": bool(text), "answer": text,
                "model": data.get("model"), "usage": data.get("usage")}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:300]}


def opencode_config(model: str = "qwen3-coder", server: str | None = None,
                    provider: str = "strata") -> dict:
    """opencode.json pronto: provider locale OpenAI-compat + permessi."""
    base = (server or ai_server_url()).rstrip("/")
    return {
        "$schema": "https://opencode.ai/config.json",
        "model": f"{provider}/{model}",
        "provider": {provider: {
            "npm": "@ai-sdk/openai-compatible",
            "name": f"VTool local ({provider})",
            "options": {"baseURL": base},
            "models": {model: {"name": model}}}},
        "permission": {"edit": "ask", "bash": "ask"},
        "instructions": ["AGENTS.md"],
    }


def strata_connect_guide() -> dict:
    return {"steps": [
        "Installa Strata dal repo ufficiale Niko1221/Strata (MIT)",
        "Avvia: strata launch  (server locale 127.0.0.1:8080)",
        "In VTool: VTOOL_AI_SERVER=http://127.0.0.1:8080/v1",
        "Verifica: python -m vtool ai probe",
        "OpenCode: python -m vtool ai opencode-config > opencode.json"],
        "models_note": "Qwen3.8-Flash-Next / Qwen4 pack Strata: "
                       "download grandi, controlla VRAM/RAM/SSD prima"}


__all__ = ["ai_server_url", "detect_integrations", "probe_server",
           "chat_completion", "opencode_config", "strata_connect_guide"]
