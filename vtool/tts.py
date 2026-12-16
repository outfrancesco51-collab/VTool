"""Text-to-speech di VTool, stile voce navigatore (italiano).

Tre backend, nessun download automatico:
- ``webspeech``: piano JSON per la Web Speech API del browser; la UI
  sceglie la voce italiana del sistema (su Chrome e' tipicamente
  "Google italiano", la stessa famiglia di voce del navigatore).
  VTool non incorpora ne' ridistribuisce voci Google: usa quella gia'
  presente nel browser dell'utente.
- ``piper``: Piper locale se l'utente configura binario+modello
  (``VTOOL_PIPER_BIN`` / ``VTOOL_PIPER_MODEL``), sintesi WAV offline.
- ``gtts``: pacchetto opzionale gTTS se installato (richiede rete).

Il testo viene normalizzato "da navigatore": abbreviazioni espanse,
URL rimossi, pause tra frasi, chunking per utterance brevi e chiare.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

NAVIGATOR_PRESET = {"lang": "it-IT", "rate": 0.98, "pitch": 1.0,
                    "volume": 1.0, "voice_hint": "Google italiano"}
_ABBREV = [(r"\bSig\.", "Signor"), (r"\bSig\.ra\b", "Signora"),
           (r"\bDott\.", "Dottor"), (r"\bIng\.", "Ingegner"),
           (r"\bkm/h\b", "chilometri orari"), (r"\bkm\b", "chilometri"),
           (r"\bm\b(?=\s*\d)", "metri"), (r"\bca\.", "circa"),
           (r"\bes\.", "per esempio"), (r"\becc\.", "eccetera"),
           (r"\bmin\b", "minuti"), (r"\bsec\b", "secondi"),
           (r"\bGB\b", "gigabyte"), (r"\bMB\b", "megabyte")]
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_MD_RE = re.compile(r"[*_`#>]+|\[(.*?)\]\(.*?\)")


def normalize_for_speech(text: str) -> str:
    """Rende il testo leggibile a voce alta, stile annunci navigatore."""
    t = _URL_RE.sub(" ", str(text or ""))
    t = _MD_RE.sub(lambda m: m.group(1) or " ", t)
    for pat, rep in _ABBREV:
        t = re.sub(pat, rep, t)
    t = re.sub(r"(\d+),(\d+)", r"\1 virgola \2", t)
    t = t.replace("&", " e ").replace("/", " / ")
    t = re.sub(r"\s+", " ", t).strip()
    if t and t[-1] not in ".!?":
        t += "."
    return t


def chunk_text(text: str, max_chars: int = 180) -> list[str]:
    """Divide in utterance brevi su confini di frase/parola."""
    t = normalize_for_speech(text)
    if not t:
        return []
    sentences = re.split(r"(?<=[.!?])\s+", t)
    chunks, cur = [], ""
    for s in sentences:
        while len(s) > max_chars:
            cut = s.rfind(" ", 0, max_chars)
            cut = cut if cut > 40 else max_chars
            if cur:
                chunks.append(cur); cur = ""
            chunks.append(s[:cut].strip()); s = s[cut:].strip()
        if len(cur) + len(s) + 1 <= max_chars:
            cur = f"{cur} {s}".strip()
        else:
            if cur:
                chunks.append(cur)
            cur = s
    if cur:
        chunks.append(cur)
    return [c for c in chunks if c]


@dataclass
class TTSConfig:
    backend: str = "webspeech"       # webspeech | piper | gtts | auto
    lang: str = "it-IT"
    rate: float = 0.98
    pitch: float = 1.0
    volume: float = 1.0
    voice_hint: str = "Google italiano"
    piper_bin: str = field(default_factory=lambda:
                           os.environ.get("VTOOL_PIPER_BIN", "piper"))
    piper_model: str = field(default_factory=lambda:
                             os.environ.get("VTOOL_PIPER_MODEL", ""))
    cache_dir: str = field(default_factory=lambda: os.environ.get(
        "VTOOL_TTS_CACHE", str(Path.home() / ".vtool" / "tts-cache")))

    @classmethod
    def from_settings(cls, settings=None) -> "TTSConfig":
        cfg = cls()
        if settings is not None:
            for name in ("backend", "lang", "rate", "pitch", "volume",
                         "voice_hint"):
                val = getattr(settings, f"tts_{name}", None)
                if val not in (None, ""):
                    setattr(cfg, name, val)
        cfg.rate = max(0.5, min(2.0, float(cfg.rate)))
        cfg.pitch = max(0.5, min(2.0, float(cfg.pitch)))
        cfg.volume = max(0.0, min(1.0, float(cfg.volume)))
        return cfg


def backend_status(cfg: TTSConfig | None = None) -> dict:
    cfg = cfg or TTSConfig()
    piper_ok = bool(cfg.piper_model and Path(cfg.piper_model).expanduser()
                    .exists() and shutil.which(cfg.piper_bin))
    try:
        import gtts  # noqa: F401
        gtts_ok = True
    except Exception:
        gtts_ok = False
    return {"webspeech": True, "piper": piper_ok, "gtts": gtts_ok,
            "piper_model": cfg.piper_model or None,
            "note": "webspeech usa la voce italiana del browser "
                    "(Chrome: Google italiano); piper/gtts opzionali, "
                    "nessun download automatico"}


def speech_plan(text: str, cfg: TTSConfig | None = None) -> dict:
    """Piano utterance per la UI (Web Speech API), stile navigatore."""
    cfg = cfg or TTSConfig()
    chunks = chunk_text(text)
    return {"ok": bool(chunks), "backend": "webspeech",
            "lang": cfg.lang, "rate": cfg.rate, "pitch": cfg.pitch,
            "volume": cfg.volume, "voice_hint": cfg.voice_hint,
            "prefer_voices": [cfg.voice_hint, "Google italiano",
                              "Microsoft Elsa", "it-IT"],
            "utterances": [{"text": c, "pause_after_ms": 180}
                           for c in chunks],
            "chars": sum(len(c) for c in chunks)}


def _cache_path(cfg: TTSConfig, text: str, ext: str) -> Path:
    key = hashlib.sha256(
        f"{cfg.backend}|{cfg.lang}|{cfg.rate}|{text}".encode()).hexdigest()
    return Path(cfg.cache_dir).expanduser() / f"{key[:24]}.{ext}"


def synthesize(text: str, out_path: str | Path | None = None,
               cfg: TTSConfig | None = None) -> dict:
    """Sintetizza con piper/gtts se disponibili; altrimenti piano web."""
    cfg = cfg or TTSConfig()
    spoken = " ".join(chunk_text(text))
    if not spoken:
        return {"ok": False, "error": "testo vuoto"}
    status = backend_status(cfg)
    backend = cfg.backend
    if backend == "auto":
        backend = "piper" if status["piper"] else (
            "gtts" if status["gtts"] else "webspeech")
    if backend == "webspeech":
        return {"ok": True, "backend": "webspeech",
                "plan": speech_plan(text, cfg),
                "note": "sintesi nel browser via Web Speech API"}
    if backend == "piper":
        if not status["piper"]:
            return {"ok": False, "backend": "piper",
                    "error": "Piper non configurato: imposta "
                             "VTOOL_PIPER_MODEL (file .onnx locale) e "
                             "installa il binario piper"}
        out = Path(out_path).expanduser() if out_path else \
            _cache_path(cfg, spoken, "wav")
        out.parent.mkdir(parents=True, exist_ok=True)
        if not out.exists():
            proc = subprocess.run(
                [cfg.piper_bin, "--model",
                 str(Path(cfg.piper_model).expanduser()),
                 "--output_file", str(out)],
                input=spoken.encode(), capture_output=True, timeout=120)
            if proc.returncode != 0 or not out.exists():
                return {"ok": False, "backend": "piper",
                        "error": proc.stderr.decode(errors="replace")[:400]}
        return {"ok": True, "backend": "piper", "path": str(out),
                "bytes": out.stat().st_size}
    if backend == "gtts":
        if not status["gtts"]:
            return {"ok": False, "backend": "gtts",
                    "error": "gTTS non installato (pip install gTTS); "
                             "richiede rete, nessun download automatico"}
        out = Path(out_path).expanduser() if out_path else \
            _cache_path(cfg, spoken, "mp3")
        out.parent.mkdir(parents=True, exist_ok=True)
        if not out.exists():
            from gtts import gTTS
            gTTS(spoken, lang=cfg.lang.split("-")[0]).save(str(out))
        return {"ok": True, "backend": "gtts", "path": str(out),
                "bytes": out.stat().st_size}
    return {"ok": False, "error": f"backend sconosciuto: {backend}"}


def announce_result(title: str, channel: str = "", duration: str = "") -> str:
    """Frase da navigatore per annunciare un risultato di ricerca."""
    parts = [f"Risultato trovato: {title}"]
    if channel:
        parts.append(f"canale {channel}")
    if duration:
        parts.append(f"durata {duration}")
    return normalize_for_speech(", ".join(parts))


__all__ = ["NAVIGATOR_PRESET", "TTSConfig", "backend_status", "chunk_text",
           "normalize_for_speech", "speech_plan", "synthesize",
           "announce_result"]
