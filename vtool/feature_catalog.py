"""Catalogo funzionalità/settings con stato onesto.

Stato: implemented = codice reale collegato e testato; config = impostazione
persistente validata (effetto dove il modulo la legge, UI la mostra sempre);
planned = dichiarato, non ancora implementato. Nessun padding: le voci
settings derivano dallo schema reale (406), le feature dal codice presente.
Ispirazioni dichiarate (idee, non codice): vector search stile heyvector,
strumenti immagine tipo Photoshop, modelli locali stile Strata/Ollama,
NLE timeline/keyframe stile Venturi (GPL, solo concetti), compositing nodi.
"""
from __future__ import annotations

FEATURES: list[dict] = [
    # ricerca
    ("Ricerca multi-provider API pubbliche", "Ricerca", "implemented"),
    ("Query expansion IT/EN sinonimi/frase/intitle", "Ricerca", "implemented"),
    ("Fan-out provider pesato con budget", "Ricerca", "implemented"),
    ("Rerank MMR anti-duplicati + explain", "Ricerca", "implemented"),
    ("Ricerca espansa paginata parallela", "Ricerca", "implemented"),
    ("Match % spiegato per risultato", "Ricerca", "implemented"),
    ("Anteprima thumbnail/preview/embed", "Ricerca", "implemented"),
    ("Registro provider + extractor yt-dlp installati", "Ricerca", "implemented"),
    ("core/vtool_dlp wrapper cache/retry/format scoring", "Ricerca", "implemented"),
    ("Vector search embedding metadati (heyvector-style, originale)", "Ricerca", "implemented"),
    ("Ricerca immagini multi-sorgente", "Ricerca", "implemented"),
    ("Lens OCR/oggetti generici (no identità)", "Ricerca", "implemented"),
    ("Migliaia di siti garantiti", "Ricerca", "planned"),
    # AI / RL
    ("RL ensemble bandit+DQN+PPO Hedge/UCB/replay", "AI", "implemented"),
    ("Feedback utente che aggiorna pesi RL", "AI", "implemented"),
    ("A/B logging query hashata", "AI", "implemented"),
    ("Chatbot locale Qwen via Ollama/Unsloth/llama.cpp", "AI", "implemented"),
    ("Router intenti PyTorch/NumPy locale", "AI", "implemented"),
    ("Vision presenza persona/scena, training 400-600 img", "AI", "implemented"),
    ("Chunking video 10-15min+ per vision locale", "AI", "implemented"),
    ("Auto-tune GGUF/AWQ profili RAM/VRAM", "AI", "implemented"),
    ("Riconoscimento facciale / identificazione persone", "AI", "planned"),
    ("Modelli locali catalogo tipo Strata (config utente)", "AI", "config"),
    # musica
    ("Player offline libreria utente + cache configurabile", "Musica", "implemented"),
    ("Playlist/coda/like persistenti UI", "Musica", "implemented"),
    ("FX WebAudio EQ10/bass/reverb/8D", "Musica", "implemented"),
    ("Raccomandazione embedding metadati + feedback", "Musica", "implemented"),
    ("Catalogo schema 440 brani 11 lingue (metadati)", "Musica", "implemented"),
    ("Identifica brano da foto/OCR/testo", "Musica", "implemented"),
    ("Audio copyrighted nel catalogo", "Musica", "planned"),
    # party / MCP
    ("Party codice invito + chat relay", "Party", "implemented"),
    ("WebRTC PeerJS data/voce + fallback LAN", "Party", "implemented"),
    ("MCP server stdio 10 tool", "Integrazioni", "implemented"),
    ("Config Claude/Claude Code/Codex/Gemini", "Integrazioni", "implemented"),
    # compositing / immagine
    ("Crate Rust vtool-composite node graph", "Compositing", "implemented"),
    ("Layer/timeline/keyframe/easing", "Compositing", "implemented"),
    ("Maschere feather + blend modes", "Compositing", "implemented"),
    ("Blur/bloom/glow/chromatic/vignette/grade", "Compositing", "implemented"),
    ("Transform 3D camera prospettica", "Compositing", "implemented"),
    ("Render frame PPM/PNG CPU", "Compositing", "implemented"),
    ("Backend wgpu GPU reale", "Compositing", "planned"),
    ("Strumenti immagine brush/eraser/clone/fill/selection", "Immagine", "implemented"),
    ("UI Vue timeline/nodi compositing", "Compositing", "implemented"),
    ("Export video MP4 dal compositor Rust", "Compositing", "planned"),
    # piattaforme / CLI
    ("CLI Rust search/download/music/party/composite/ai/settings", "CLI", "implemented"),
    ("Profilo Windows CMD/PowerShell", "Piattaforme", "implemented"),
    ("Profilo Linux", "Piattaforme", "implemented"),
    ("Profilo Raspberry aarch64 (docs+lite)", "Piattaforme", "config"),
    ("Profilo VM senza GPU", "Piattaforme", "config"),
    ("Profilo mini 854x480", "Piattaforme", "config"),
    ("Profilo PSP lite no_std-friendly (non testato PSP)", "Piattaforme", "planned"),
    ("Logo ufficiale SVG/PNG/ICO generabile", "Brand", "implemented"),
    ("Temi personalizzabili UI", "UI", "implemented"),
    ("406 impostazioni cercabili persistenti", "UI", "implemented"),
]

# Prefissi settings realmente letti da UI/backend (effetto immediato o API).
_WIRED_PREFIXES = ("theme_", "ui_radius", "fx_", "music_cache", "party_",
                   "chat_", "ai_profile", "ai_endpoint", "ai_model")


def catalog() -> dict:
    from .settings_schema import build_schema
    schema = build_schema()
    settings = []
    for item in schema:
        wired = item["key"].startswith(_WIRED_PREFIXES)
        settings.append({
            "name": item["label"], "key": item["key"],
            "group": item["group"], "type": item["type"],
            "status": "implemented" if wired else "config",
            "note": "collegata UI/backend" if wired else
                    "persistente validata; effetto nel modulo che la legge",
        })
    features = [{"name": n, "group": g, "status": s} for n, g, s in FEATURES]
    counts: dict[str, int] = {}
    for entry in features + settings:
        counts[entry["status"]] = counts.get(entry["status"], 0) + 1
    return {"features": features, "settings": settings,
            "total": len(features) + len(settings),
            "feature_count": len(features), "setting_count": len(settings),
            "by_status": counts,
            "honest_note": "implemented=collegato/testato, config=persistente "
                           "validato, planned=dichiarato non fatto. "
                           "'Migliaia siti' e GPU wgpu reale sono planned, "
                           "non promessi come presenti."}
