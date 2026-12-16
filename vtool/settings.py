"""Impostazioni persistenti di VTool (JSON in ``~/.vtool/settings.json``).

Caricamento tollerante: file assente o corrotto -> valori di default.
Aggiornamenti validati: enum fuori lista ignorati, numeri clampati,
provider deduplicati e limitati a quelli noti.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

DEFAULT_PATH = Path.home() / ".vtool" / "settings.json"
KNOWN_PROVIDERS = ("youtube", "dailymotion", "archive", "commons",
                   "soundcloud", "vimeo", "twitch", "tiktok",
                   "peertube", "loc", "nasa")
SCORING_ENGINES = ("stable", "beta")
RL_ENGINES = ("rl", "drl", "ppo", "ensemble", "hybrid")
QUALITIES = ("best", "4320", "2160", "1440", "1080", "720", "480",
             "360", "audio")


@dataclass
class Settings:
    """Preferenze utente; i default rispecchiano il comportamento v0.3.0."""

    inline_preview: bool = True
    scoring_engine: str = "stable"      # stable | beta
    beta_8k: bool = False               # funzioni 8K sperimentali
    rl_engine: str = "rl"               # rl | drl | ppo
    providers: list = field(default_factory=lambda: [
        "youtube", "dailymotion", "peertube", "archive", "commons", "nasa", "loc", "soundcloud"])
    training_intensity: float = 1.0     # clamp 0.1..5.0
    blur_faces: bool = False            # offusca volti nelle anteprime
    quality: str = "best"
    profile: str = "default"
    vision: bool = False                # analisi OpenCV/YOLOv5 opzionale
    deep_search: bool = True            # ricerca approfondita multi-pass
    max_variants: int = 16              # varianti query max (clamp 1..32)
    llm_model: str = "Qwen/Qwen3-8B"    # modello Unsloth configurabile
    llm_enabled: bool = False           # mai download automatici
    vram_gb: float = 8.0                # budget GPU (clamp 2..80)
    quantization: str = "4bit"          # 4bit | 8bit | none
    cache_dir: str = ""                 # cache SSD (vuoto = ~/.vtool/cache)
    cache_max_mb: int = 2048            # clamp 64..65536
    tts_backend: str = "webspeech"      # webspeech | piper | gtts | auto
    tts_lang: str = "it-IT"
    tts_rate: float = 0.98              # clamp 0.5..2.0
    tts_pitch: float = 1.0
    tts_volume: float = 1.0
    tts_voice_hint: str = "Google italiano"
    tts_enabled: bool = True

    def to_dict(self) -> dict:
        """Serializza in dict JSON-compatibile."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict | None) -> "Settings":
        """Costruisce da dict applicando validazione e clamp."""
        s = cls()
        if isinstance(data, dict):
            _apply(s, data)
        return s


def _as_bool(value, current: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        if value.strip().lower() in ("1", "true", "si", "sì", "yes", "on"):
            return True
        if value.strip().lower() in ("0", "false", "no", "off"):
            return False
    if isinstance(value, (int, float)):
        return bool(value)
    return current


def _apply(s: Settings, patch: dict) -> None:
    """Applica ``patch`` a ``s`` in-place, ignorando chiavi/valori invalidi."""
    for name in ("inline_preview", "beta_8k", "blur_faces", "vision",
                 "deep_search", "llm_enabled"):
        if name in patch:
            setattr(s, name, _as_bool(patch[name], getattr(s, name)))
    if patch.get("scoring_engine") in SCORING_ENGINES:
        s.scoring_engine = patch["scoring_engine"]
    if patch.get("rl_engine") in RL_ENGINES:
        s.rl_engine = patch["rl_engine"]
    if str(patch.get("quality", "")) in QUALITIES:
        s.quality = str(patch["quality"])
    if isinstance(patch.get("providers"), (list, tuple)):
        seen, providers = set(), []
        for p in patch["providers"]:
            p = str(p).strip().lower()
            if p in KNOWN_PROVIDERS and p not in seen:
                seen.add(p)
                providers.append(p)
        if providers:  # lista vuota/invalida: conserva la precedente
            s.providers = providers
    try:
        if "max_variants" in patch:
            s.max_variants = max(1, min(32, int(patch["max_variants"])))
    except (TypeError, ValueError):
        pass
    try:
        if "training_intensity" in patch:
            s.training_intensity = max(
                0.1, min(5.0, float(patch["training_intensity"])))
    except (TypeError, ValueError):
        pass
    if isinstance(patch.get("llm_model"), str) and patch["llm_model"].strip():
        s.llm_model = patch["llm_model"].strip()[:200]
    if patch.get("quantization") in ("4bit", "8bit", "none"):
        s.quantization = patch["quantization"]
    if isinstance(patch.get("cache_dir"), str):
        s.cache_dir = patch["cache_dir"].strip()[:500]
    try:
        if "vram_gb" in patch:
            s.vram_gb = max(2.0, min(80.0, float(patch["vram_gb"])))
        if "cache_max_mb" in patch:
            s.cache_max_mb = max(64, min(65536, int(patch["cache_max_mb"])))
    except (TypeError, ValueError):
        pass
    if patch.get("tts_backend") in ("webspeech", "piper", "gtts", "auto"):
        s.tts_backend = patch["tts_backend"]
    for _k in ("tts_lang", "tts_voice_hint"):
        if isinstance(patch.get(_k), str) and patch[_k].strip():
            setattr(s, _k, patch[_k].strip()[:80])
    if "tts_enabled" in patch:
        s.tts_enabled = _as_bool(patch["tts_enabled"], s.tts_enabled)
    try:
        if "tts_rate" in patch:
            s.tts_rate = max(0.5, min(2.0, float(patch["tts_rate"])))
        if "tts_pitch" in patch:
            s.tts_pitch = max(0.5, min(2.0, float(patch["tts_pitch"])))
        if "tts_volume" in patch:
            s.tts_volume = max(0.0, min(1.0, float(patch["tts_volume"])))
    except (TypeError, ValueError):
        pass
    if isinstance(patch.get("profile"), str):
        profile = re.sub(r"[^A-Za-z0-9_-]", "", patch["profile"].strip())
        if profile:
            s.profile = profile[:64]


def _resolve(path) -> Path:
    return Path(path).expanduser() if path else DEFAULT_PATH


def load_settings(path=None) -> Settings:
    """Legge le impostazioni da ``path`` (default ~/.vtool/settings.json)."""
    try:
        data = json.loads(_resolve(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return Settings()
    return Settings.from_dict(data if isinstance(data, dict) else None)


def save_settings(s: Settings, path=None) -> Path:
    """Salva ``s`` (validata) su disco e restituisce il percorso usato."""
    s = Settings.from_dict(s.to_dict() if isinstance(s, Settings) else s)
    target = _resolve(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(s.to_dict(), indent=2, ensure_ascii=False)
                      + "\n", encoding="utf-8")
    return target


def update_settings(patch: dict, path=None) -> Settings:
    """Carica, applica ``patch`` validata, salva e restituisce il risultato."""
    s = load_settings(path)
    if isinstance(patch, dict):
        _apply(s, patch)
    save_settings(s, path)
    return s
