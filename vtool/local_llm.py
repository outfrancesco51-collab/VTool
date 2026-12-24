"""Local LLM chat client: Ollama / llama.cpp(Unsloth) / OpenAI-compatible.

The user chooses endpoint + model id (any Qwen build they already have,
including abliterated/uncensored GGUF served by Ollama or llama.cpp).
VTool never downloads weights. If the endpoint is unreachable the chat
falls back to the extractive RAG over current search results and says
so in ``source`` — never a fake model answer.

Video understanding: ``plan_video_chunks`` splits a 10-15+ minute video
into overlapping chunks with frame timestamps the UI extracts via
canvas; each chunk's frames go to the vision model, then a text pass
aggregates chunk summaries. Frame budget adapts to the HW profile.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass

__all__ = ["LocalLLMConfig", "chat", "plan_video_chunks",
           "aggregate_chunk_summaries", "DEFAULT_MODELS"]

DEFAULT_MODELS = [
    {"id": "qwen3:8b", "kind": "chat", "params_b": 8.0,
     "endpoint_hint": "ollama", "note": "Chat generale, Q4 in 6 GB VRAM."},
    {"id": "qwen3:4b", "kind": "chat", "params_b": 4.0,
     "endpoint_hint": "ollama", "note": "Veloce, profili piccoli/CPU."},
    {"id": "qwen2.5vl:7b", "kind": "vision", "params_b": 7.0,
     "endpoint_hint": "ollama", "note": "Vision immagini/frame video."},
    {"id": "custom-abliterated", "kind": "any", "params_b": 8.0,
     "endpoint_hint": "ollama/llama.cpp",
     "note": "Id libero: incolla il nome del tuo modello locale "
             "(anche Qwen abliterated/uncensored GGUF). VTool non "
             "scarica pesi e non giudica la scelta."},
]

_KINDS = ("ollama", "openai", "llama.cpp", "unsloth")


@dataclass
class LocalLLMConfig:
    endpoint: str = "http://127.0.0.1:11434"   # Ollama default
    model: str = "qwen3:8b"
    kind: str = "ollama"                        # ollama | openai
    profile: str = "12gb-vram"
    context: int = 8192
    temperature: float = 0.7
    timeout_s: float = 120.0

    @classmethod
    def from_payload(cls, data: dict | None) -> "LocalLLMConfig":
        data = data or {}
        kind = str(data.get("kind") or "ollama").lower()
        if kind in ("llama.cpp", "unsloth", "llamacpp"):
            kind = "openai"  # llama.cpp server speaks OpenAI API
        endpoint = str(data.get("endpoint") or
                       ("http://127.0.0.1:11434" if kind == "ollama"
                        else "http://127.0.0.1:8080")).rstrip("/")
        return cls(endpoint=endpoint,
                   model=str(data.get("model") or "qwen3:8b"),
                   kind=kind if kind in _KINDS else "ollama",
                   profile=str(data.get("profile") or "12gb-vram"),
                   context=max(1024, min(int(data.get("context") or 8192),
                                         131072)),
                   temperature=max(0.0, min(float(
                       data.get("temperature", 0.7)), 2.0)))


def _post_json(url: str, payload: dict, timeout: float) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as res:
        return json.loads(res.read().decode("utf-8", "replace"))


def _ollama_messages(messages: list[dict]) -> list[dict]:
    out = []
    for m in messages:
        item = {"role": m.get("role", "user"),
                "content": str(m.get("content") or "")}
        images = [str(x).split(",", 1)[-1] for x in (m.get("images") or [])]
        if images:
            item["images"] = images
        out.append(item)
    return out


def _openai_messages(messages: list[dict]) -> list[dict]:
    out = []
    for m in messages:
        images = m.get("images") or []
        if not images:
            out.append({"role": m.get("role", "user"),
                        "content": str(m.get("content") or "")})
            continue
        content = [{"type": "text",
                    "text": str(m.get("content") or "Descrivi.")}]
        for img in images:
            url = str(img)
            if not url.startswith("data:"):
                url = f"data:image/jpeg;base64,{url}"
            content.append({"type": "image_url",
                            "image_url": {"url": url}})
        out.append({"role": m.get("role", "user"), "content": content})
    return out


def chat(messages: list[dict], config: LocalLLMConfig | None = None,
         rag_results: list | None = None,
         system: str | None = None) -> dict:
    """Chat with the user's local model; honest RAG fallback offline."""
    cfg = config or LocalLLMConfig()
    msgs = ([{"role": "system", "content": system}] if system else []) \
        + list(messages or [])
    from .hardware_profiles import auto_tune
    tune = auto_tune(8.0, cfg.profile, cfg.context)
    try:
        if cfg.kind == "ollama":
            data = _post_json(f"{cfg.endpoint}/api/chat", {
                "model": cfg.model, "stream": False,
                "messages": _ollama_messages(msgs),
                "options": {**tune["ollama_options"],
                            "temperature": cfg.temperature},
            }, cfg.timeout_s)
            answer = (data.get("message") or {}).get("content", "")
        else:
            data = _post_json(f"{cfg.endpoint}/v1/chat/completions", {
                "model": cfg.model, "temperature": cfg.temperature,
                "messages": _openai_messages(msgs),
            }, cfg.timeout_s)
            answer = (((data.get("choices") or [{}])[0].get("message")
                       or {}).get("content", ""))
        if not answer:
            raise ValueError("risposta vuota dal modello locale")
        return {"ok": True, "answer": answer, "source": cfg.kind,
                "model": cfg.model, "endpoint": cfg.endpoint,
                "tune": tune["runtime"], "citations": []}
    except (urllib.error.URLError, OSError, ValueError, KeyError) as exc:
        question = next((str(m.get("content") or "") for m in
                         reversed(msgs) if m.get("role") == "user"), "")
        from .rag_chat import rag_answer
        rag = rag_answer(question, rag_results or [], None)
        return {"ok": True, "source": "rag-fallback", "model": cfg.model,
                "endpoint": cfg.endpoint,
                "answer": ("⚠️ Modello locale non raggiungibile "
                           f"({cfg.endpoint}, {type(exc).__name__}). "
                           "Avvia Ollama/llama.cpp o correggi endpoint/"
                           "modello nelle impostazioni chat.\n\n"
                           + rag["answer"]),
                "citations": rag.get("citations", []),
                "grounded": rag.get("grounded", False)}


def plan_video_chunks(duration_s: float, profile: str = "12gb-vram",
                      chunk_s: float = 75.0, overlap_s: float = 10.0,
                      frames_per_chunk: int | None = None) -> dict:
    """Chunk plan for long videos (10-15+ min): timestamps to extract.

    Small profiles get fewer frames per chunk (vision KV pressure);
    overlap keeps actions crossing a boundary visible in both chunks.
    """
    duration = max(0.0, float(duration_s or 0))
    if frames_per_chunk is None:
        frames_per_chunk = 6 if "6gb" in profile or "cpu" in profile \
            else 10 if "12gb" in profile else 8
    frames_per_chunk = max(2, min(int(frames_per_chunk), 16))
    chunk_s = max(20.0, float(chunk_s))
    step = max(10.0, chunk_s - max(0.0, float(overlap_s)))
    chunks, start, idx = [], 0.0, 0
    while start < duration or (idx == 0 and duration == 0):
        end = min(duration, start + chunk_s) if duration else chunk_s
        span = max(1.0, end - start)
        stamps = [round(start + span * (i + 0.5) / frames_per_chunk, 2)
                  for i in range(frames_per_chunk)]
        chunks.append({"index": idx, "start_s": round(start, 2),
                       "end_s": round(end, 2), "frame_timestamps": stamps,
                       "prompt": (f"Frame del video da {start:.0f}s a "
                                  f"{end:.0f}s: descrivi scena, azioni e "
                                  "oggetti generici. Presenza di persone "
                                  "solo come presenza, mai identità.")})
        if end >= duration:
            break
        start += step
        idx += 1
        if idx > 200:  # 4h+ safety bound
            break
    return {"duration_s": duration, "profile": profile,
            "chunk_s": chunk_s, "overlap_s": overlap_s,
            "frames_per_chunk": frames_per_chunk,
            "total_frames": sum(len(c["frame_timestamps"]) for c in chunks),
            "chunks": chunks,
            "aggregate_prompt": ("Riassumi il video dai riassunti dei chunk "
                                 "in ordine temporale, segnalando cambi "
                                 "scena e momenti chiave con timestamp.")}


def aggregate_chunk_summaries(summaries: list[str],
                             config: LocalLLMConfig | None = None) -> dict:
    joined = "\n".join(f"[chunk {i + 1}] {s}"
                       for i, s in enumerate(summaries or []))
    if not joined.strip():
        return {"ok": False, "answer": "Nessun chunk da aggregare.",
                "source": "none"}
    return chat([{"role": "user",
                  "content": "Riassumi questo video dai chunk:\n" + joined}],
                config=config)
