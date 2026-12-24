"""MCP server VTool (stdio, JSON-RPC 2.0) — originale, zero dipendenze.

Uso:  python -m vtool.mcp_server
Config pronte in docs/mcp/ per Claude Desktop, Claude Code, Codex, Gemini.
Tool esposti = stesse funzioni reali dell'app (ricerca, provider, musica,
settings, party, hardware, compositing demo-info). Nessun download
automatico, nessuna identificazione persone, download solo con diritti.
"""
from __future__ import annotations

import json
import sys

TOOLS = [
    {"name": "vtool_search_expanded",
     "description": "Ricerca video espansa multi-provider paginata parallela "
                    "con dedup, rerank MMR e match % spiegato.",
     "inputSchema": {"type": "object", "properties": {
         "query": {"type": "string"}, "pages": {"type": "integer", "default": 2},
         "per_page": {"type": "integer", "default": 15}},
         "required": ["query"]}},
    {"name": "vtool_providers",
     "description": "Registro provider: API pubbliche + extractor yt-dlp "
                    "installati, con limiti onesti di copertura.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "vtool_search_plan",
     "description": "Piano di ricerca: varianti query pesate + fan-out provider.",
     "inputSchema": {"type": "object", "properties": {
         "query": {"type": "string"}}, "required": ["query"]}},
    {"name": "vtool_music_catalog",
     "description": "Cerca nel catalogo musicale metadati (schema) / libreria.",
     "inputSchema": {"type": "object", "properties": {
         "query": {"type": "string", "default": ""},
         "language": {"type": "string", "default": ""}}}},
    {"name": "vtool_music_identify",
     "description": "Aiuta a identificare un brano da testo/OCR cover "
                    "(fuzzy metadata, non fingerprint audio).",
     "inputSchema": {"type": "object", "properties": {
         "text": {"type": "string"}}, "required": ["text"]}},
    {"name": "vtool_settings_search",
     "description": "Cerca nelle 406 impostazioni VTool raggruppate.",
     "inputSchema": {"type": "object", "properties": {
         "query": {"type": "string", "default": ""}}}},
    {"name": "vtool_party_create",
     "description": "Crea party WebRTC/PeerJS e restituisce codice invito.",
     "inputSchema": {"type": "object", "properties": {
         "host": {"type": "string", "default": "Host"},
         "title": {"type": "string", "default": "VTool Party"}}}},
    {"name": "vtool_hardware_profiles",
     "description": "Profili hardware + auto-tune modelli locali GGUF/AWQ.",
     "inputSchema": {"type": "object", "properties": {
         "profile": {"type": "string", "default": "8gb-ram-6gb-vram"},
         "params_b": {"type": "number", "default": 8}}}},
    {"name": "vtool_chat_intent",
     "description": "Router intenti chatbot locale (regole + modello PyTorch/NumPy).",
     "inputSchema": {"type": "object", "properties": {
         "text": {"type": "string"}}, "required": ["text"]}},
    {"name": "vtool_composite_info",
     "description": "Info crate Rust vtool-composite: nodi, timeline, "
                    "keyframe, effetti, profili piattaforma.",
     "inputSchema": {"type": "object", "properties": {}}},
]


def call_tool(name: str, args: dict) -> dict:
    args = args or {}
    if name == "vtool_search_expanded":
        from .provider_registry import search_expanded
        return search_expanded(str(args["query"]),
                               pages=int(args.get("pages", 2)),
                               per_page=int(args.get("per_page", 15)),
                               max_results=60)
    if name == "vtool_providers":
        from .provider_registry import registry
        reg = registry()
        reg["extractors"] = {k: v for k, v in reg["extractors"].items()
                             if k != "items"}
        return reg
    if name == "vtool_search_plan":
        from .advanced_search import extended_search_plan
        return extended_search_plan(str(args["query"]))
    if name == "vtool_music_catalog":
        from .music_reco import seed_catalog
        q = str(args.get("query", "")).lower()
        lang = str(args.get("language", "")).lower()
        tracks = [t for t in seed_catalog()
                  if (not lang or t.get("language") == lang)
                  and (not q or q in f"{t.get('title','')} {t.get('artist','')} "
                                     f"{t.get('genre','')}".lower())]
        return {"tracks": tracks[:40], "note": "catalogo schema metadati"}
    if name == "vtool_music_identify":
        from .music_identify import identify_song
        return identify_song(text=str(args["text"]))
    if name == "vtool_settings_search":
        from .settings_schema import search_schema
        return search_schema(str(args.get("query", "")))
    if name == "vtool_party_create":
        from .party_codes import PartyRegistry
        return PartyRegistry().create(str(args.get("host", "Host")),
                                      str(args.get("title", "VTool Party")))
    if name == "vtool_hardware_profiles":
        from .hardware_profiles import PRESETS, auto_tune
        profile = str(args.get("profile", "8gb-ram-6gb-vram"))
        return {"profiles": list(PRESETS),
                "auto_tune": auto_tune(float(args.get("params_b", 8)), profile)}
    if name == "vtool_chat_intent":
        from .chat_torch import predict_intent
        return predict_intent(str(args["text"]))
    if name == "vtool_composite_info":
        return {"crate": "rust/vtool-composite (Rust 100%, zero dipendenze core)",
                "nodes": ["source", "transform3d", "blur", "bloom", "glow",
                          "chromatic", "mask", "blend", "grade", "output"],
                "timeline": "keyframe + easing su ogni parametro",
                "render": "frame PPM/PNG, CPU fallback, wgpu-ready design",
                "profiles": ["windows", "linux", "raspberry", "vm", "mini",
                             "psp-lite (core no_std-friendly, non testato su PSP)"],
                "license_note": "Implementazione originale VTool MIT; "
                                "Venturi (GPL-3.0) solo ispirazione concettuale, "
                                "nessun codice copiato."}
    raise ValueError(f"tool sconosciuto: {name}")


def handle(request: dict) -> dict | None:
    method = request.get("method", "")
    req_id = request.get("id")
    if method.startswith("notifications/"):
        return None
    try:
        if method == "initialize":
            result = {"protocolVersion": "2024-11-05",
                      "capabilities": {"tools": {}},
                      "serverInfo": {"name": "vtool-mcp", "version": "6.5.1.0"}}
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": TOOLS}
        elif method == "tools/call":
            params = request.get("params") or {}
            payload = call_tool(params.get("name", ""),
                                params.get("arguments") or {})
            result = {"content": [{"type": "text",
                                   "text": json.dumps(payload, ensure_ascii=False,
                                                      default=str)[:60000]}],
                      "isError": False}
        else:
            return {"jsonrpc": "2.0", "id": req_id,
                    "error": {"code": -32601, "message": f"method {method}"}}
    except Exception as exc:
        result = {"content": [{"type": "text", "text": f"Errore: {exc}"}],
                  "isError": True}
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            response = handle(json.loads(line))
        except json.JSONDecodeError:
            continue
        if response is not None:
            sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
