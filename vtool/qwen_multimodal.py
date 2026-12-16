"""Servizio multimodale Qwen (immagine + audio), opzionale e onesto.

Modelli in catalogo (verificati sul web il 2026-12-16):

* Immagine: ``Qwen/Qwen-Image-2.1`` (generatore 7B, generazione + editing,
  licenza Qwen Research, **non commerciale**) e
  ``Qwen/Qwen-Image-2.1-Turbo`` (stessa architettura, 8 step di denoising
  con schedule salvata nel checkpoint, CFG consigliato 1.0).
* Audio/omni: ``Qwen/Qwen2-Audio-7B-Instruct``,
  ``Qwen/Qwen3-Omni-30B-A3B-Instruct`` / ``-Thinking`` / ``-Captioner``
  (MoE 30B totali, ~3B attivi: in memoria contano i 30B),
  ``Qwen/Qwen2.5-Omni-3B`` e ``Qwen/Qwen2.5-Omni-7B``.
* Voce: ``Qwen/Qwen3-TTS-12Hz-0.6B-Base`` / ``-1.7B-Base`` e
  ``Qwen/Qwen3-ASR-0.6B`` / ``Qwen/Qwen3-ASR-1.7B``.

Principi (gli stessi di ``unsloth_module_service``):

* **Nessun download automatico.** ``diffusers``/``transformers``/``unsloth``
  sono importati in modo lazy solo dentro :meth:`QwenMultimodalService.load`.
  Con ``allow_download=False`` (default) ai loader passa
  ``local_files_only=True`` e un rifiuto di quel kwarg NON viene aggirato
  ritentando senza: meglio un errore esplicito che GB scaricati a sorpresa.
* **Fallback dichiarato, mai simulato.** Senza backend caricato:
  l'immagine diventa un *prompt pack* JSON (nessuna immagine finta),
  l'audio viene descritto dai soli metadati WAV calcolati con la stdlib
  (nessuna trascrizione inventata), il TTS restituisce uno *speech pack*
  (nessun WAV finto).
* **Stime, non misure.** Il planner VRAM/RAM e' un modello aritmetico con
  assunzioni esplicite, tarato sul budget di default 8 GB VRAM / 16 GB RAM;
  ogni piano porta ``is_measurement=False``.
* **Fine-tuning preparato, non eseguito.** Validazione dataset JSONL,
  configurazione LoRA, stima memoria e comando/script generati come dati:
  questo modulo non lancia mai subprocess di training.

Configurazione: default < dict/object "settings-like" (anche annidato in
``qwen_multimodal``/``multimodal``) < variabili d'ambiente ``VTOOL_MM_*``
(con fallback su ``VTOOL_VRAM_GB``/``VTOOL_RAM_GB``/
``VTOOL_ALLOW_MODEL_DOWNLOAD`` condivise col servizio Unsloth).
"""
from __future__ import annotations

import array
import hashlib
import importlib.util
import inspect
import json
import math
import os
import re
import shlex
import sys
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path

__all__ = [
    "CATALOG", "DEFAULT_ASR_MODEL", "DEFAULT_AUDIO_MODEL",
    "DEFAULT_CAPTION_MODEL", "DEFAULT_IMAGE_MODEL", "DEFAULT_TTS_MODEL",
    "KINDS", "LoRAConfig", "ModelSpec", "MultimodalConfig",
    "MultimodalPlan", "QwenMultimodalService", "build_prompt_pack",
    "build_speech_pack", "catalog", "finetune_script", "get_model",
    "plan_multimodal", "prepare_finetune", "validate_dataset_jsonl",
    "validate_dataset_records", "wav_metadata",
]

DEFAULT_IMAGE_MODEL = "Qwen/Qwen-Image-2.1-Turbo"
DEFAULT_AUDIO_MODEL = "Qwen/Qwen2.5-Omni-7B"
DEFAULT_CAPTION_MODEL = "Qwen/Qwen3-Omni-30B-A3B-Captioner"
DEFAULT_TTS_MODEL = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
DEFAULT_ASR_MODEL = "Qwen/Qwen3-ASR-0.6B"
KINDS = ("image", "audio", "caption", "tts", "asr")
QUANTIZATIONS = ("auto", "4bit", "8bit", "fp8", "bf16")
OFFLOADS = ("auto", "none", "model", "sequential")
# Byte effettivi per parametro, scale di quantizzazione incluse (stima
# prudente, non il teorico bits/8).
_BYTES_PER_PARAM = {"4bit": 0.55, "8bit": 1.05, "fp8": 1.05, "bf16": 2.0}
_RUNTIME_OVERHEAD_GB = 0.6
_USABLE_VRAM_FRACTION = 0.92
_QWEN_RESEARCH = "Qwen Research License (non commerciale)"


@dataclass(frozen=True)
class ModelSpec:
    """Un modello del catalogo; i parametri servono al planner.

    ``companion_params_b`` conta i pesi ausiliari che devono stare in
    memoria insieme al modello principale (per Qwen-Image-2.1 il text
    encoder Qwen3-VL da ~8B oltre al generatore 7B): ignorarli farebbe
    sembrare "da 8 GB" un modello che in VRAM non ci sta.
    ``active_params_b`` (MoE) NON riduce la memoria: i pesi totali
    devono comunque essere residenti o offloadati.
    """

    model_id: str
    kind: str                      # image | audio | caption | tts | asr
    tasks: tuple
    params_b: float
    companion_params_b: float = 0.0
    active_params_b: float | None = None
    license: str = "da verificare sulla model card"
    default_steps: int | None = None
    default_guidance: float | None = None
    backend_hint: str = "transformers"
    notes: str = ""

    @property
    def total_params_b(self) -> float:
        return self.params_b + self.companion_params_b

    def to_dict(self) -> dict:
        data = asdict(self)
        data["tasks"] = list(self.tasks)
        data["total_params_b"] = self.total_params_b
        return data


def _spec(model_id, kind, tasks, params, **kw):
    return ModelSpec(model_id, kind, tuple(tasks), params, **kw)


CATALOG = {spec.model_id: spec for spec in [
    _spec("Qwen/Qwen-Image-2.1", "image", ("generate", "edit"), 7.0,
          companion_params_b=8.0, license=_QWEN_RESEARCH, default_steps=40,
          backend_hint="diffusers:QwenImage21Pipeline",
          notes="generazione + editing unificati; text encoder ~8B a parte"),
    _spec("Qwen/Qwen-Image-2.1-Turbo", "image", ("generate", "edit"), 7.0,
          companion_params_b=8.0, license=_QWEN_RESEARCH, default_steps=8,
          default_guidance=1.0, backend_hint="diffusers:QwenImage21Pipeline",
          notes="8 step con schedule nel checkpoint; niente LoRA Turbo extra"),
    _spec("Qwen/Qwen2-Audio-7B-Instruct", "audio",
          ("describe", "transcribe", "chat"), 7.0,
          backend_hint="transformers:Qwen2AudioForConditionalGeneration"),
    _spec("Qwen/Qwen3-Omni-30B-A3B-Instruct", "audio",
          ("describe", "transcribe", "chat", "caption"), 30.0,
          active_params_b=3.0,
          backend_hint="transformers:Qwen3OmniMoeForConditionalGeneration",
          notes="MoE: 30B residenti, ~3B attivi per token"),
    _spec("Qwen/Qwen3-Omni-30B-A3B-Thinking", "audio",
          ("describe", "chat", "reason"), 30.0, active_params_b=3.0,
          backend_hint="transformers:Qwen3OmniMoeForConditionalGeneration",
          notes="variante reasoning del 30B-A3B"),
    _spec("Qwen/Qwen3-Omni-30B-A3B-Captioner", "caption", ("caption",), 30.0,
          active_params_b=3.0,
          backend_hint="transformers:Qwen3OmniMoeForConditionalGeneration",
          notes="captioning audio dedicato; pesante per 8 GB VRAM"),
    _spec("Qwen/Qwen2.5-Omni-3B", "audio",
          ("describe", "transcribe", "chat"), 3.0,
          backend_hint="transformers:Qwen2_5OmniForConditionalGeneration",
          notes="l'omni che sta davvero in 8 GB VRAM"),
    _spec("Qwen/Qwen2.5-Omni-7B", "audio",
          ("describe", "transcribe", "chat"), 7.0,
          backend_hint="transformers:Qwen2_5OmniForConditionalGeneration"),
    _spec("Qwen/Qwen3-TTS-12Hz-0.6B-Base", "tts", ("synthesize",), 0.6,
          notes="codec 12 Hz; variante Base (voice clone con riferimento)"),
    _spec("Qwen/Qwen3-TTS-12Hz-1.7B-Base", "tts", ("synthesize",), 1.7,
          notes="codec 12 Hz; variante Base (voice clone con riferimento)"),
    _spec("Qwen/Qwen3-ASR-0.6B", "asr", ("transcribe",), 0.6,
          notes="ASR multilingue + identificazione lingua"),
    _spec("Qwen/Qwen3-ASR-1.7B", "asr", ("transcribe",), 1.7,
          notes="ASR multilingue + identificazione lingua, piu' accurato"),
]}


def catalog(kind: str | None = None) -> list[dict]:
    """Catalogo serializzabile, opzionalmente filtrato per ``kind``."""
    return [s.to_dict() for s in CATALOG.values()
            if kind is None or s.kind == kind]


def get_model(model_id: str, kind: str = "audio") -> ModelSpec:
    """Spec dal catalogo; per id ignoti stima i parametri dal nome.

    La stima e' dichiarata nelle note: un ``-13B`` nel nome non e' una
    scheda tecnica, e il planner la tratta come tale.
    """
    model_id = str(model_id or "").strip()
    if model_id in CATALOG:
        return CATALOG[model_id]
    # Accetta anche il solo nome senza organizzazione ("Qwen3-ASR-0.6B").
    for spec in CATALOG.values():
        if spec.model_id.split("/", 1)[-1].lower() == model_id.lower():
            return spec
    match = re.search(r"(\d+(?:\.\d+)?)\s*b\b", model_id.lower())
    params = float(match.group(1)) if match else 7.0
    return ModelSpec(model_id or DEFAULT_AUDIO_MODEL, kind, (), params,
                     notes="modello fuori catalogo: parametri stimati dal nome")


def _as_bool(value, current: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("1", "true", "si", "sì", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off", ""):
            return False
    if isinstance(value, (int, float)):
        return bool(value)
    return current


def _clamp(value, low, high, current):
    try:
        return max(low, min(high, type(current)(value)))
    except (TypeError, ValueError):
        return current


@dataclass
class MultimodalConfig:
    """Configurazione del servizio; da settings dict/object e/o env."""

    image_model: str = DEFAULT_IMAGE_MODEL
    audio_model: str = DEFAULT_AUDIO_MODEL
    caption_model: str = DEFAULT_CAPTION_MODEL
    tts_model: str = DEFAULT_TTS_MODEL
    asr_model: str = DEFAULT_ASR_MODEL
    allow_download: bool = False       # mai download automatici
    auto_load: bool = False            # le operazioni non caricano da sole
    trust_remote_code: bool = False
    prefer_unsloth: bool = False       # backend Unsloth per audio/omni
    vram_gb: float = 8.0
    ram_gb: float = 16.0
    cpu_cores: int = 8
    quantization: str = "auto"         # auto | 4bit | 8bit | fp8 | bf16
    offload: str = "auto"              # auto | none | model | sequential
    device: str = "auto"               # auto | cuda | cpu
    image_steps: int = 0               # 0 = default del modello (Turbo: 8)
    image_width: int = 1024
    image_height: int = 1024
    guidance_scale: float = 0.0        # 0 = default del modello
    seed: int | None = None
    output_dir: str = "~/.vtool/output/multimodal"
    cache_dir: str = "~/.vtool/cache/multimodal"

    def model_for(self, kind: str) -> str:
        return {"image": self.image_model, "audio": self.audio_model,
                "caption": self.caption_model, "tts": self.tts_model,
                "asr": self.asr_model}[kind]

    def spec_for(self, kind: str, model: str | None = None) -> ModelSpec:
        return get_model(model or self.model_for(kind), kind)

    @classmethod
    def from_settings(cls, settings=None, env: dict | None = None):
        """Default < settings < env ``VTOOL_MM_*`` (env vince)."""
        cfg = cls()
        if settings is not None:
            if not isinstance(settings, dict):
                settings = (settings.to_dict() if hasattr(settings, "to_dict")
                            else dict(getattr(settings, "__dict__", {})))
            flat = dict(settings)
            for section in ("qwen_multimodal", "multimodal", "qwen_mm"):
                if isinstance(settings.get(section), dict):
                    flat.update(settings[section])
            cfg._apply(flat)
        cfg._apply_env(os.environ if env is None else env)
        return cfg

    _KEYS = {
        "image_model": "image_model", "mm_image_model": "image_model",
        "audio_model": "audio_model", "mm_audio_model": "audio_model",
        "caption_model": "caption_model", "tts_model": "tts_model",
        "asr_model": "asr_model",
        "allow_download": "allow_download",
        "allow_model_download": "allow_download",
        "auto_load": "auto_load", "trust_remote_code": "trust_remote_code",
        "prefer_unsloth": "prefer_unsloth",
        "vram_gb": "vram_gb", "ram_gb": "ram_gb", "cpu_cores": "cpu_cores",
        "quantization": "quantization", "mm_quantization": "quantization",
        "offload": "offload", "device": "device",
        "image_steps": "image_steps", "steps": "image_steps",
        "image_width": "image_width", "width": "image_width",
        "image_height": "image_height", "height": "image_height",
        "guidance_scale": "guidance_scale", "seed": "seed",
        "output_dir": "output_dir", "cache_dir": "cache_dir",
    }
    _BOOLS = ("allow_download", "auto_load", "trust_remote_code",
              "prefer_unsloth")
    _STRINGS = ("image_model", "audio_model", "caption_model", "tts_model",
                "asr_model", "output_dir", "cache_dir")

    def _apply(self, data: dict) -> None:
        for key, value in data.items():
            attr = self._KEYS.get(str(key).strip().lower())
            if attr is None or value is None:
                continue
            if attr in self._STRINGS:
                if str(value).strip():
                    setattr(self, attr, str(value).strip())
            elif attr in self._BOOLS:
                setattr(self, attr, _as_bool(value, getattr(self, attr)))
            elif attr == "quantization":
                q = str(value).strip().lower().replace(" ", "")
                # "none"/"16bit" arrivano dalle Settings esistenti di VTool.
                q = {"4": "4bit", "8": "8bit", "16": "bf16", "16bit": "bf16",
                     "none": "bf16", "fp16": "bf16"}.get(q, q)
                if q in QUANTIZATIONS:
                    self.quantization = q
            elif attr == "offload":
                if str(value).strip().lower() in OFFLOADS:
                    self.offload = str(value).strip().lower()
            elif attr == "device":
                if str(value).strip().lower() in ("auto", "cuda", "cpu"):
                    self.device = str(value).strip().lower()
            elif attr == "image_steps":
                self.image_steps = _clamp(value, 0, 200, self.image_steps)
            elif attr in ("image_width", "image_height"):
                # Multipli di 16: i VAE dei modelli immagine li richiedono.
                v = _clamp(value, 256, 4096, getattr(self, attr))
                setattr(self, attr, max(256, (v // 16) * 16))
            elif attr == "guidance_scale":
                self.guidance_scale = _clamp(value, 0.0, 30.0,
                                             self.guidance_scale)
            elif attr == "seed":
                try:
                    self.seed = int(value)
                except (TypeError, ValueError):
                    pass
            elif attr == "cpu_cores":
                self.cpu_cores = _clamp(value, 1, 256, self.cpu_cores)
            else:  # vram_gb / ram_gb
                setattr(self, attr, _clamp(value, 0.5, 1024.0,
                                           getattr(self, attr)))

    def _apply_env(self, env: dict) -> None:
        mapping = {
            "VTOOL_MM_IMAGE_MODEL": "image_model",
            "VTOOL_MM_AUDIO_MODEL": "audio_model",
            "VTOOL_MM_CAPTION_MODEL": "caption_model",
            "VTOOL_MM_TTS_MODEL": "tts_model",
            "VTOOL_MM_ASR_MODEL": "asr_model",
            "VTOOL_MM_ALLOW_DOWNLOAD": "allow_download",
            "VTOOL_ALLOW_MODEL_DOWNLOAD": "allow_download",
            "VTOOL_MM_AUTO_LOAD": "auto_load",
            "VTOOL_MM_TRUST_REMOTE_CODE": "trust_remote_code",
            "VTOOL_MM_PREFER_UNSLOTH": "prefer_unsloth",
            "VTOOL_MM_VRAM_GB": "vram_gb", "VTOOL_VRAM_GB": "vram_gb",
            "VTOOL_MM_RAM_GB": "ram_gb", "VTOOL_RAM_GB": "ram_gb",
            "VTOOL_CPU_CORES": "cpu_cores",
            "VTOOL_MM_QUANTIZATION": "quantization",
            "VTOOL_MM_OFFLOAD": "offload", "VTOOL_MM_DEVICE": "device",
            "VTOOL_MM_IMAGE_STEPS": "image_steps",
            "VTOOL_MM_IMAGE_WIDTH": "image_width",
            "VTOOL_MM_IMAGE_HEIGHT": "image_height",
            "VTOOL_MM_GUIDANCE_SCALE": "guidance_scale",
            "VTOOL_MM_SEED": "seed",
            "VTOOL_MM_OUTPUT_DIR": "output_dir",
            "VTOOL_CACHE_DIR": "cache_dir",
        }
        # Ordine di inserzione: le VTOOL_MM_* specifiche vincono sulle
        # condivise solo se elencate dopo; qui le condivise vanno prima.
        ordered = sorted(mapping.items(),
                         key=lambda kv: kv[0].startswith("VTOOL_MM_"))
        self._apply({dst: env[src] for src, dst in ordered
                     if env.get(src) not in (None, "")})


# --------------------------------------------------------------------------
# Planner VRAM/RAM (modello aritmetico, tarato su 8 GB VRAM / 16 GB RAM).
# --------------------------------------------------------------------------

@dataclass
class MultimodalPlan:
    model: str
    kind: str
    quantization: str
    weights_gb: float
    activation_gb: float
    overhead_gb: float
    vram_gb: float
    ram_gb: float
    fits_vram: bool
    fits_ram: bool
    offload: str                 # none | model | sequential | cpu
    cpu_offload_gb: float
    ram_needed_gb: float
    recommended_batch: int
    steps: int | None = None
    guidance_scale: float | None = None
    width: int | None = None
    height: int | None = None
    recommended_width: int | None = None
    recommended_height: int | None = None
    license: str = ""
    warnings: list = field(default_factory=list)
    is_measurement: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def _activation_gb(spec: ModelSpec, width: int, height: int,
                   audio_seconds: float) -> float:
    """Buffer di lavoro stimato: latenti/VAE per immagine, encoder per audio."""
    if spec.kind == "image":
        megapixels = (width * height) / 1_000_000
        return round(0.4 + 0.9 * megapixels, 3)
    if spec.kind in ("tts", "asr"):
        return 0.4
    # Audio/omni: encoder + KV crescono con la durata, con un tetto.
    return round(min(2.0, 0.6 + 0.01 * max(0.0, audio_seconds)), 3)


def plan_multimodal(cfg: MultimodalConfig, kind: str = "image",
                    model: str | None = None, width: int | None = None,
                    height: int | None = None, steps: int | None = None,
                    audio_seconds: float = 30.0) -> MultimodalPlan:
    """Piano per il budget configurato: quant, offload, step, risoluzione.

    Su 8 GB VRAM: Qwen-Image-2.1 (15B totali col text encoder) richiede
    4bit + offload sequenziale anche in Turbo; gli omni 30B-A3B non
    stanno nemmeno in 16 GB RAM a 4bit (16.5 GB di soli pesi) e il piano
    lo dice, suggerendo Qwen2.5-Omni-7B/3B; TTS/ASR piccoli stanno in
    bf16 senza quantizzazione.
    """
    if kind not in KINDS:
        raise ValueError(f"kind sconosciuto: {kind!r} (validi: {KINDS})")
    spec = cfg.spec_for(kind, model)
    width = width or cfg.image_width
    height = height or cfg.image_height
    usable = cfg.vram_gb * _USABLE_VRAM_FRACTION
    activation = _activation_gb(spec, width, height, audio_seconds)
    warnings: list[str] = []
    if "stimati" in spec.notes:
        warnings.append("parametri stimati dal nome del modello: "
                        "verifica la model card prima di fidarti del piano")
    if "non commerciale" in spec.license:
        warnings.append(f"licenza {spec.license}: uso commerciale non "
                        "consentito senza licenza separata")

    def weights(quant: str) -> float:
        return spec.total_params_b * _BYTES_PER_PARAM[quant]

    def fits(quant: str) -> bool:
        return (weights(quant) + activation + _RUNTIME_OVERHEAD_GB <= usable)

    if cfg.device == "cpu":
        quant = "bf16" if cfg.quantization == "auto" else cfg.quantization
    elif cfg.quantization == "auto":
        quant = next((q for q in ("bf16", "8bit", "4bit") if fits(q)), "4bit")
    else:
        quant = cfg.quantization
        if not fits(quant):
            warnings.append(f"{quant} forzata non entra in "
                            f"{cfg.vram_gb:g} GB VRAM: offload necessario")
    total_weights = weights(quant)
    fits_vram = cfg.device != "cpu" and fits(quant)

    if cfg.device == "cpu":
        offload = "cpu"
        cpu_offload = total_weights
        warnings.append("device=cpu: inferenza lentissima per modelli "
                        "multimodali, valuta la GPU con offload")
    elif fits_vram:
        offload, cpu_offload = "none", 0.0
        if cfg.offload not in ("auto", "none"):
            warnings.append(f"offload={cfg.offload} richiesto ma non "
                            "necessario a questo budget: ignorato")
    else:
        # Offload sequenziale quando i pesi da soli superano la VRAM utile
        # (componenti spostati uno alla volta); model offload altrimenti.
        needed = ("sequential" if total_weights > usable else "model")
        offload = needed if cfg.offload == "auto" else cfg.offload
        if offload == "none":
            warnings.append("offload=none ma il modello non entra in VRAM: "
                            "probabile OOM, usa offload auto/sequential")
            cpu_offload = 0.0
        else:
            gpu_room = max(0.0, usable - activation - _RUNTIME_OVERHEAD_GB)
            cpu_offload = max(0.0, total_weights - gpu_room)
            warnings.append(
                f"offload {offload}: ~{cpu_offload:.1f} GB di pesi in RAM, "
                "inferenza piu' lenta ma fattibile" if offload == needed
                else f"offload {offload} forzato (consigliato: {needed})")
    # Con offload (model o sequential) TUTTI i pesi devono risiedere in
    # RAM ed essere spostati in VRAM a turno: la RAM necessaria segue i
    # pesi totali, non solo la parte fuori VRAM al picco. E' per questo
    # che un omni 30B a 4bit (16.5 GB di pesi) non sta in 16 GB RAM.
    resident_ram = total_weights if offload in ("model", "sequential",
                                                "cpu") else 0.0
    ram_needed = round(resident_ram + activation + 1.5, 2)  # + runtime/OS
    fits_ram = ram_needed <= cfg.ram_gb
    if not fits_ram:
        warnings.append(
            f"RAM stimata necessaria {ram_needed:.1f} GB > {cfg.ram_gb:g} GB "
            "configurati: scegli un modello piu' piccolo"
            + (" (es. Qwen/Qwen2.5-Omni-7B o -3B)" if spec.params_b >= 30
               else " o aumenta la RAM"))
    if spec.active_params_b and spec.active_params_b < spec.params_b:
        warnings.append(f"MoE {spec.params_b:g}B totali / "
                        f"{spec.active_params_b:g}B attivi: la memoria segue "
                        "i parametri totali, non quelli attivi")

    plan_steps = plan_guidance = None
    rec_w = rec_h = None
    if kind == "image":
        plan_steps = steps or cfg.image_steps or spec.default_steps or 40
        if spec.default_steps == 8 and plan_steps != 8:
            warnings.append("Turbo ha la schedule da 8 step nel checkpoint: "
                            f"steps={plan_steps} puo' degradare il risultato")
        plan_guidance = (cfg.guidance_scale or spec.default_guidance
                         or 4.0)
        # Oltre ~1.1 Mpx su 8 GB l'attivazione VAE rischia l'OOM anche
        # con offload: consiglia una risoluzione ridotta in proporzione.
        max_pixels = 1_100_000 if cfg.vram_gb <= 8 else 4_200_000
        if width * height > max_pixels:
            scale = math.sqrt(max_pixels / (width * height))
            rec_w = max(256, int(width * scale) // 16 * 16)
            rec_h = max(256, int(height * scale) // 16 * 16)
            warnings.append(f"{width}x{height} e' rischioso su "
                            f"{cfg.vram_gb:g} GB VRAM: consigliato "
                            f"{rec_w}x{rec_h}")
        else:
            rec_w, rec_h = width, height
    return MultimodalPlan(
        model=spec.model_id, kind=kind, quantization=quant,
        weights_gb=round(total_weights, 3), activation_gb=activation,
        overhead_gb=_RUNTIME_OVERHEAD_GB, vram_gb=cfg.vram_gb,
        ram_gb=cfg.ram_gb, fits_vram=fits_vram, fits_ram=fits_ram,
        offload=offload, cpu_offload_gb=round(cpu_offload, 3),
        ram_needed_gb=ram_needed,
        recommended_batch=1 if (not fits_vram or cfg.vram_gb <= 8) else 2,
        steps=plan_steps, guidance_scale=plan_guidance,
        width=width if kind == "image" else None,
        height=height if kind == "image" else None,
        recommended_width=rec_w, recommended_height=rec_h,
        license=spec.license, warnings=warnings)


# --------------------------------------------------------------------------
# Metadati audio WAV con la sola stdlib (fallback onesto, nessuna ASR).
# --------------------------------------------------------------------------

def wav_metadata(path) -> dict:
    """Statistiche reali di un WAV PCM: durata, RMS, picco, silenzi.

    Legge a blocchi (file lunghi senza caricarli in RAM). Per formati
    non-WAV o compressi restituisce ``supported=False`` con il motivo:
    mai numeri inventati.
    """
    target = Path(path).expanduser()
    info = {"path": str(target), "format": target.suffix.lower().lstrip("."),
            "supported": False, "is_measurement": True}
    try:
        info["size_bytes"] = target.stat().st_size
    except OSError as exc:
        info["error"] = f"file non leggibile: {exc}"
        return info
    try:
        with wave.open(str(target), "rb") as wav:
            channels, width = wav.getnchannels(), wav.getsampwidth()
            rate, frames = wav.getframerate(), wav.getnframes()
            info.update(channels=channels, sample_width_bytes=width,
                        sample_rate_hz=rate, frames=frames,
                        duration_s=round(frames / rate, 3) if rate else None)
            if wav.getcomptype() != "NONE" or width not in (1, 2, 4):
                info["error"] = (f"WAV compresso o sample width {width}B: "
                                 "statistiche non calcolate")
                return info
            typecode = {1: "b", 2: "h", 4: "i"}[width]
            full_scale = float(2 ** (8 * width - 1))
            total = peak = silent = crossings = 0
            sum_sq = 0.0
            previous = 0
            while True:
                raw = wav.readframes(65536)
                if not raw:
                    break
                samples = array.array(typecode)
                samples.frombytes(raw[:len(raw) - len(raw) % width])
                if sys.byteorder == "big":
                    samples.byteswap()
                if width == 1:  # WAV 8-bit e' unsigned, centrato su 128
                    samples = array.array(
                        "b", [min(127, s + 128) if s < 0 else s - 128
                              for s in samples])
                for sample in samples:
                    total += 1
                    sum_sq += float(sample) * sample
                    peak = max(peak, abs(sample))
                    if abs(sample) < full_scale * 0.01:
                        silent += 1
                    if (sample < 0) != (previous < 0) and sample and previous:
                        crossings += 1
                    previous = sample
    except (wave.Error, EOFError, OSError) as exc:
        info["error"] = f"non e' un WAV PCM leggibile dalla stdlib: {exc}"
        return info
    info["supported"] = True
    if total:
        info.update(
            rms=round(math.sqrt(sum_sq / total) / full_scale, 6),
            peak=round(peak / full_scale, 6),
            silence_ratio=round(silent / total, 4),
            zero_crossing_rate=round(crossings / total, 6),
            samples_analyzed=total)
    return info


def _file_fingerprint(path) -> dict:
    target = Path(path).expanduser()
    digest = hashlib.sha256()
    try:
        with target.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return {"path": str(target), "size_bytes": target.stat().st_size,
                "sha256": digest.hexdigest()}
    except OSError as exc:
        return {"path": str(target), "error": str(exc)}


def build_prompt_pack(prompt: str, spec: ModelSpec, plan: MultimodalPlan,
                      negative_prompt: str = "", seed: int | None = None,
                      input_images=()) -> dict:
    """Prompt pack riproducibile da usare con un backend vero piu' tardi."""
    pack = {
        "type": "qwen_image_prompt_pack", "version": 1,
        "model": spec.model_id, "license": spec.license,
        "prompt": prompt, "negative_prompt": negative_prompt,
        "width": plan.recommended_width or plan.width,
        "height": plan.recommended_height or plan.height,
        "steps": plan.steps, "guidance_scale": plan.guidance_scale,
        "seed": seed, "input_images": [_file_fingerprint(p)
                                       for p in input_images],
        "plan": plan.to_dict(),
        "note": "nessuna immagine generata: manca un backend caricato; "
                "questo pack contiene tutto per generarla dopo",
    }
    pack["pack_sha256"] = hashlib.sha256(json.dumps(
        pack, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return pack


def build_speech_pack(text: str, spec: ModelSpec, plan: MultimodalPlan,
                      voice: str = "", language: str = "",
                      reference_audio: str | None = None) -> dict:
    """Speech pack TTS: testo e impostazioni, nessun audio sintetizzato."""
    return {
        "type": "qwen_tts_speech_pack", "version": 1,
        "model": spec.model_id, "license": spec.license, "text": text,
        "voice": voice, "language": language,
        "reference_audio": (_file_fingerprint(reference_audio)
                            if reference_audio else None),
        "characters": len(text), "words": len(text.split()),
        "plan": plan.to_dict(),
        "note": "nessun audio sintetizzato: manca un backend caricato",
    }


# --------------------------------------------------------------------------
# Fine-tuning LoRA: configurazione, validazione dataset, comando preparato.
# Nulla viene eseguito: il training resta una scelta esplicita dell'utente.
# --------------------------------------------------------------------------

@dataclass
class LoRAConfig:
    """Configurazione LoRA validata per image/audio/omni/tts/asr."""

    task: str = "image"                # image | audio | omni | tts | asr
    base_model: str = DEFAULT_IMAGE_MODEL
    dataset_path: str = ""
    output_dir: str = "~/.vtool/output/lora"
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    learning_rate: float = 1e-4
    epochs: float = 3.0
    batch_size: int = 1
    grad_accumulation: int = 8
    target_modules: tuple = ("q_proj", "k_proj", "v_proj", "o_proj")
    max_length: int = 1024             # token (audio/testo)
    resolution: int = 1024             # lato immagine (task image)
    quantization: str = "4bit"         # base quantizzata (QLoRA) di default
    gradient_checkpointing: bool = True
    seed: int = 42
    train_script: str = "train_qwen_lora.py"   # script utente, non incluso

    def __post_init__(self):
        if self.task not in ("image", "audio", "omni", "tts", "asr"):
            raise ValueError(f"task LoRA sconosciuto: {self.task!r}")
        self.r = _clamp(self.r, 1, 256, 16)
        self.alpha = _clamp(self.alpha, 1, 1024, 32)
        self.dropout = _clamp(self.dropout, 0.0, 0.9, 0.05)
        self.learning_rate = _clamp(self.learning_rate, 1e-7, 1e-2, 1e-4)
        self.epochs = _clamp(self.epochs, 0.1, 100.0, 3.0)
        self.batch_size = _clamp(self.batch_size, 1, 64, 1)
        self.grad_accumulation = _clamp(self.grad_accumulation, 1, 256, 8)
        self.max_length = _clamp(self.max_length, 64, 131072, 1024)
        self.resolution = max(256, _clamp(self.resolution, 256, 4096,
                                          1024) // 16 * 16)
        if self.quantization not in QUANTIZATIONS:
            self.quantization = "4bit"
        if isinstance(self.target_modules, (list, tuple)):
            modules = tuple(str(m).strip() for m in self.target_modules
                            if str(m).strip())
            self.target_modules = modules or ("q_proj", "v_proj")
        else:
            self.target_modules = ("q_proj", "v_proj")

    @classmethod
    def from_dict(cls, data: dict | None) -> "LoRAConfig":
        if not isinstance(data, dict):
            return cls()
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})

    def to_dict(self) -> dict:
        data = asdict(self)
        data["target_modules"] = list(self.target_modules)
        data["effective_batch"] = self.batch_size * self.grad_accumulation
        return data


# Campi accettati per task: (alternative per il testo, campo file, obblig.)
_DATASET_RULES = {
    "image": (("prompt", "caption", "text"), "image", False),
    "image_edit": (("prompt", "instruction", "text"), "image", True),
    "audio": (("text", "response", "caption", "transcript", "answer"),
              "audio", True),
    "omni": (("text", "response", "caption", "transcript", "answer"),
             "audio", True),
    "caption": (("caption", "text"), "audio", True),
    "tts": (("text", "transcript"), "audio", True),
    "asr": (("transcript", "text"), "audio", True),
}
_AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".opus"}
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def _record_text(record: dict, fields) -> str:
    for name in fields:
        value = record.get(name)
        if isinstance(value, str) and value.strip():
            return value.strip()
    messages = record.get("messages")   # formato chat omni/audio
    if isinstance(messages, list):
        parts = []
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            content = msg.get("content")
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                parts.extend(str(c.get("text", "")) for c in content
                             if isinstance(c, dict) and c.get("text"))
        return " ".join(p for p in parts if p).strip()
    return ""


def _record_file(record: dict, field_name: str) -> str:
    value = record.get(field_name)
    if isinstance(value, str) and value.strip():
        return value.strip()
    messages = record.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            content = msg.get("content") if isinstance(msg, dict) else None
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict):
                        ref = part.get(field_name) or part.get(
                            "path" if part.get("type") == field_name else "")
                        if isinstance(ref, str) and ref.strip():
                            return ref.strip()
    return ""


def validate_dataset_records(records, task: str = "image",
                             base_dir=None, check_files: bool = True,
                             max_errors: int = 50) -> dict:
    """Valida record gia' parsati; errori per riga, duplicati segnalati."""
    if task not in _DATASET_RULES:
        raise ValueError(f"task dataset sconosciuto: {task!r} "
                         f"(validi: {sorted(_DATASET_RULES)})")
    text_fields, file_field, file_required = _DATASET_RULES[task]
    exts = _IMAGE_EXTS if file_field == "image" else _AUDIO_EXTS
    errors, warnings, seen = [], [], {}
    valid = duplicates = 0
    total_chars = 0
    for index, record in enumerate(records, start=1):
        line_errors = []
        if not isinstance(record, dict):
            line_errors.append("record non e' un oggetto JSON")
            record = {}
        text = _record_text(record, text_fields)
        if not text:
            line_errors.append(f"testo assente (campi accettati: "
                               f"{', '.join(text_fields)} o messages)")
        ref = _record_file(record, file_field)
        if file_required and not ref:
            line_errors.append(f"campo '{file_field}' obbligatorio per "
                               f"task {task}")
        if ref:
            suffix = Path(ref).suffix.lower()
            if suffix and suffix not in exts:
                warnings.append({"line": index, "warning":
                                 f"estensione {suffix} insolita per "
                                 f"{file_field}"})
            if check_files and not ref.startswith(("http://", "https://")):
                candidate = Path(ref).expanduser()
                if base_dir and not candidate.is_absolute():
                    candidate = Path(base_dir) / candidate
                if not candidate.is_file():
                    line_errors.append(f"file non trovato: {ref}")
        fingerprint = hashlib.sha256(
            f"{text}\0{ref}".encode()).hexdigest()
        if text and fingerprint in seen:
            duplicates += 1
            warnings.append({"line": index, "warning":
                             f"duplicato della riga {seen[fingerprint]}"})
        elif text:
            seen[fingerprint] = index
        if line_errors:
            if len(errors) < max_errors:
                errors.append({"line": index, "errors": line_errors})
        else:
            valid += 1
            total_chars += len(text)
    count = len(records) if hasattr(records, "__len__") else valid
    return {"task": task, "total": count, "valid": valid,
            "invalid": count - valid, "duplicates": duplicates,
            "errors": errors, "warnings": warnings[:max_errors],
            "avg_text_chars": round(total_chars / valid, 1) if valid else 0,
            "ok": valid > 0 and valid == count}


def validate_dataset_jsonl(source, task: str = "image",
                           check_files: bool = True) -> dict:
    """Valida un dataset JSONL da path, testo JSONL o lista di dict.

    Le righe vuote sono ignorate; JSON malformato e' un errore per riga,
    non un crash. I path relativi dei file si risolvono rispetto alla
    cartella del dataset.
    """
    base_dir = None
    if isinstance(source, (list, tuple)):
        return validate_dataset_records(list(source), task, check_files=
                                        check_files)
    text = None
    if isinstance(source, (str, Path)):
        candidate = Path(source).expanduser()
        if candidate.is_file():
            base_dir = candidate.parent
            text = candidate.read_text(encoding="utf-8", errors="replace")
        elif isinstance(source, str) and ("{" in source or "\n" in source):
            text = source
        else:
            return {"task": task, "total": 0, "valid": 0, "invalid": 0,
                    "duplicates": 0, "ok": False, "warnings": [],
                    "errors": [{"line": 0, "errors":
                                [f"dataset non trovato: {source}"]}]}
    records, parse_errors = [], []
    for number, line in enumerate((text or "").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except ValueError as exc:
            records.append(None)      # mantiene l'allineamento delle righe
            parse_errors.append({"line": number,
                                 "errors": [f"JSON invalido: {exc}"]})
    report = validate_dataset_records(records, task, base_dir=base_dir,
                                      check_files=check_files)
    if parse_errors:
        bad = {e["line"] for e in parse_errors}
        report["errors"] = parse_errors + [
            e for e in report["errors"] if e["line"] not in bad]
        report["ok"] = False
    return report


def _lora_memory_estimate(cfg: MultimodalConfig, lora: LoRAConfig) -> dict:
    """Stima memoria training: pesi quantizzati + LoRA + attivazioni."""
    kind = {"omni": "audio"}.get(lora.task, lora.task)
    spec = get_model(lora.base_model, kind if kind in KINDS else "audio")
    quant = "4bit" if lora.quantization == "auto" else lora.quantization
    weights = spec.total_params_b * _BYTES_PER_PARAM[quant]
    # Trainable LoRA approssimati: 2 matrici r x hidden per modulo target
    # per layer; hidden/layer stimati dalla taglia (dichiarato, non esatto).
    hidden = max(1024, min(8192, round(1024 * math.sqrt(spec.params_b))))
    layers = max(12, min(64, round(18 + 6 * math.log2(spec.params_b + 1))))
    trainable = 2 * len(lora.target_modules) * lora.r * hidden * layers
    # Gradiente fp32 + stati AdamW (m, v) per parametro trainable.
    optimizer_gb = trainable * 12 / 1e9
    if lora.task == "image":
        activation = 0.4 + 0.9 * (lora.resolution ** 2 / 1e6)
    else:
        activation = 0.6 + lora.max_length / 4096
    activation *= lora.batch_size
    if lora.gradient_checkpointing:
        activation *= 0.35
    total = weights + optimizer_gb + activation + _RUNTIME_OVERHEAD_GB
    return {"base_model": spec.model_id, "quantization": quant,
            "weights_gb": round(weights, 2),
            "trainable_params_estimate": trainable,
            "optimizer_gb": round(optimizer_gb, 3),
            "activation_gb": round(activation, 2),
            "total_vram_gb_estimate": round(total, 2),
            "vram_gb": cfg.vram_gb, "fits_vram": total <= cfg.vram_gb * 0.92,
            "is_measurement": False,
            "method": "stima aritmetica: pesi quantizzati + AdamW su LoRA "
                      "+ attivazioni; non e' un benchmark"}


def finetune_script(lora: LoRAConfig) -> str:
    """Scheletro di script training da rivedere; generato, mai eseguito.

    Si ferma con un messaggio esplicito finche' l'utente non implementa
    il collator per la propria modalita': meglio uno stop dichiarato di
    un training che gira su dati formattati male.
    """
    return f'''#!/usr/bin/env python3
"""Training LoRA {lora.task} su {lora.base_model} — generato da VTool.

NON eseguito automaticamente. Prima di lanciarlo: rivedi il collator
per la tua modalita', verifica licenza del modello base e dataset.
Nessun download se HF_HUB_OFFLINE=1 (default nel comando preparato).
"""
import os

BASE_MODEL = {lora.base_model!r}
DATASET = {lora.dataset_path!r}
OUTPUT_DIR = {lora.output_dir!r}
LORA = {{"r": {lora.r}, "alpha": {lora.alpha}, "dropout": {lora.dropout},
        "target_modules": {list(lora.target_modules)!r}}}
LR, EPOCHS = {lora.learning_rate}, {lora.epochs}
BATCH, GRAD_ACCUM = {lora.batch_size}, {lora.grad_accumulation}


def main():
    local_only = os.environ.get("HF_HUB_OFFLINE", "1") == "1"
    try:
        from unsloth import FastVisionModel  # opzionale, preferito se c'e'
        model, tokenizer = FastVisionModel.from_pretrained(
            BASE_MODEL, load_in_4bit={lora.quantization == "4bit"},
            local_files_only=local_only)
    except ImportError:
        raise SystemExit(
            "unsloth assente: installalo oppure adatta questo script a "
            "transformers+peft (AutoModel + LoraConfig con LORA qui sopra)")
    raise SystemExit(
        "TODO utente: implementa dataset/collator per task "
        "{lora.task} e il Trainer; VTool ha preparato config e comando, "
        "il training non parte da solo.")


if __name__ == "__main__":
    main()
'''


def prepare_finetune(cfg: MultimodalConfig, lora: LoRAConfig | dict,
                     check_files: bool = True) -> dict:
    """Prepara (senza eseguire) un fine-tuning LoRA completo di comando."""
    if isinstance(lora, dict):
        lora = LoRAConfig.from_dict(lora)
    dataset = (validate_dataset_jsonl(lora.dataset_path, lora.task,
                                      check_files=check_files)
               if lora.dataset_path else
               {"ok": False, "total": 0, "valid": 0,
                "errors": [{"line": 0, "errors": ["dataset_path assente"]}],
                "warnings": []})
    memory = _lora_memory_estimate(cfg, lora)
    warnings = []
    if not dataset["ok"]:
        warnings.append("dataset non valido o incompleto: correggi gli "
                        "errori prima di lanciare il training")
    if not memory["fits_vram"]:
        warnings.append(f"training stimato {memory['total_vram_gb_estimate']} "
                        f"GB > {cfg.vram_gb:g} GB VRAM: riduci batch/"
                        "risoluzione, usa QLoRA 4bit e gradient checkpointing")
    spec = get_model(lora.base_model)
    if "non commerciale" in spec.license:
        warnings.append(f"licenza base {spec.license}: anche l'adapter "
                        "LoRA eredita il vincolo non commerciale")
    command = [sys.executable, lora.train_script,
               "--base-model", lora.base_model,
               "--dataset", lora.dataset_path or "<dataset.jsonl>",
               "--output-dir", lora.output_dir,
               "--task", lora.task, "--lora-r", str(lora.r),
               "--lora-alpha", str(lora.alpha),
               "--learning-rate", str(lora.learning_rate),
               "--epochs", str(lora.epochs),
               "--batch-size", str(lora.batch_size),
               "--grad-accumulation", str(lora.grad_accumulation),
               "--seed", str(lora.seed)]
    env = {"HF_HUB_OFFLINE": "0" if cfg.allow_download else "1",
           "CUDA_VISIBLE_DEVICES": "0" if cfg.device != "cpu" else ""}
    return {"prepared": True, "executed": False,
            "note": "comando preparato e NON eseguito: il training parte "
                    "solo se lo lanci tu dopo aver rivisto script e dataset",
            "config": lora.to_dict(), "dataset": dataset, "memory": memory,
            "command": command, "command_shell": shlex.join(command),
            "env": env, "script": finetune_script(lora),
            "warnings": warnings}


# --------------------------------------------------------------------------
# Servizio.
# --------------------------------------------------------------------------

def _call_filtered(func, kwargs: dict):
    """Chiama ``func`` passando solo i kwarg che la sua firma accetta."""
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return func(**kwargs)
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return func(**kwargs)
    return func(**{k: v for k, v in kwargs.items() if k in params})


def _backend_method(backend, names):
    for name in names:
        method = getattr(backend, name, None)
        if callable(method):
            return method
    return backend if callable(backend) else None


class QwenMultimodalService:
    """Servizio Qwen immagine/audio: backend lazy, planner, fallback.

    ``loader`` iniettabile per i test: callable ``(kind, spec, cfg, plan)
    -> backend`` oppure dict ``{kind: backend | callable}``. Protocolli
    backend accettati (duck typing, il primo metodo presente vince):

    * image: ``generate_image``/``edit_image``/pipeline diffusers chiamata
      con ``prompt=...`` che restituisce oggetto con ``.images``;
    * audio/caption/asr: ``analyze_audio``/``caption_audio``/
      ``transcribe``/``generate_text``/callable;
    * tts: ``synthesize_speech``/``tts``/``generate_speech``/callable
      che restituisce path, bytes WAV o dict.
    """

    def __init__(self, config: MultimodalConfig | None = None,
                 settings=None, env: dict | None = None, loader=None):
        self.cfg = config or MultimodalConfig.from_settings(settings, env)
        self._loader = loader
        self._backends: dict[str, object] = {}
        self.load_errors: dict[str, str] = {}

    # -- stato / planner ----------------------------------------------------
    def plan(self, kind: str = "image", **kwargs) -> MultimodalPlan:
        return plan_multimodal(self.cfg, kind, **kwargs)

    @staticmethod
    def _package_available(name: str) -> bool:
        """Presenza del pacchetto senza importarlo (niente effetti)."""
        try:
            return importlib.util.find_spec(name) is not None
        except (ImportError, ValueError):
            return False

    def availability(self) -> dict:
        return {name: self._package_available(name)
                for name in ("diffusers", "transformers", "unsloth",
                             "torch", "peft", "accelerate")}

    def status(self) -> dict:
        return {
            "models": {kind: self.cfg.model_for(kind) for kind in KINDS},
            "backends_loaded": sorted(self._backends),
            "load_errors": dict(self.load_errors),
            "allow_download": self.cfg.allow_download,
            "auto_load": self.cfg.auto_load,
            "packages_available": self.availability(),
            "fallback": {kind: ("prompt_pack" if kind == "image" else
                                "speech_pack" if kind == "tts" else
                                "wav_metadata")
                         for kind in KINDS if kind not in self._backends},
            "plans": {kind: self.plan(kind).to_dict() for kind in KINDS},
            "catalog": catalog(),
        }

    # -- caricamento lazy -----------------------------------------------------
    def load(self, kind: str, model: str | None = None) -> bool:
        """Carica il backend di ``kind`` (unico punto con import pesanti)."""
        if kind not in KINDS:
            raise ValueError(f"kind sconosciuto: {kind!r}")
        if kind in self._backends and model is None:
            return True
        spec = self.cfg.spec_for(kind, model)
        plan = self.plan(kind, model=spec.model_id)
        try:
            backend = self._resolve_loader(kind, spec, plan)
        except Exception as exc:  # ImportError, OSError HF, TypeError...
            error = f"{type(exc).__name__}: {exc}"
            if not self.cfg.allow_download:
                error += (" (download automatico disabilitato: modello "
                          "assente in locale o kwarg local_files_only "
                          "non supportato dal loader)")
            self.load_errors[kind] = error
            return False
        if backend is None:
            self.load_errors[kind] = "loader ha restituito None"
            return False
        self._backends[kind] = backend
        self.load_errors.pop(kind, None)
        return True

    def unload(self, kind: str | None = None) -> None:
        if kind is None:
            self._backends.clear()
        else:
            self._backends.pop(kind, None)

    def _resolve_loader(self, kind, spec, plan):
        if isinstance(self._loader, dict) and kind in self._loader:
            entry = self._loader[kind]
            return entry(kind, spec, self.cfg, plan) if callable(entry) \
                and not hasattr(entry, "generate_image") else entry
        if callable(self._loader):
            return self._loader(kind, spec, self.cfg, plan)
        if kind == "image":
            return self._load_diffusers(spec, plan)
        if self.cfg.prefer_unsloth and kind in ("audio", "caption"):
            return self._load_unsloth(spec, plan)
        return self._load_transformers(spec, plan)

    def _load_diffusers(self, spec, plan):
        import diffusers  # lazy: solo qui
        pipeline_cls = None
        for name in ("QwenImage21Pipeline", "QwenImagePipeline",
                     "AutoPipelineForText2Image"):
            pipeline_cls = getattr(diffusers, name, None)
            if pipeline_cls is not None:
                break
        if pipeline_cls is None:
            raise ImportError("diffusers installato ma senza pipeline "
                              "Qwen-Image: aggiorna diffusers")
        kwargs = {"local_files_only": not self.cfg.allow_download,
                  "cache_dir": str(Path(self.cfg.cache_dir).expanduser())}
        try:
            import torch
            kwargs["torch_dtype"] = torch.bfloat16
        except ImportError:
            pass
        # Nessun retry senza local_files_only: vedi docstring del modulo.
        pipe = pipeline_cls.from_pretrained(spec.model_id, **kwargs)
        if plan.offload == "sequential" and hasattr(
                pipe, "enable_sequential_cpu_offload"):
            pipe.enable_sequential_cpu_offload()
        elif plan.offload in ("model", "sequential") and hasattr(
                pipe, "enable_model_cpu_offload"):
            pipe.enable_model_cpu_offload()
        elif self.cfg.device != "cpu" and hasattr(pipe, "to"):
            pipe.to("cuda")
        for name in ("enable_vae_slicing", "enable_vae_tiling",
                     "enable_attention_slicing"):
            method = getattr(pipe, name, None)
            if callable(method):
                try:
                    method()
                except Exception:
                    pass  # ottimizzazione opzionale, non un blocco
        return pipe

    def _load_transformers(self, spec, plan):
        import transformers  # lazy: solo qui
        local_only = not self.cfg.allow_download
        common = {"local_files_only": local_only,
                  "trust_remote_code": self.cfg.trust_remote_code,
                  "cache_dir": str(Path(self.cfg.cache_dir).expanduser())}
        model_cls = None
        hint = spec.backend_hint.split(":", 1)[-1]
        for name in (hint, "AutoModelForImageTextToText",
                     "AutoModelForSpeechSeq2Seq", "AutoModel"):
            model_cls = getattr(transformers, name, None)
            if model_cls is not None and hasattr(model_cls, "from_pretrained"):
                break
        if model_cls is None:
            raise ImportError("transformers senza classi modello utilizzabili")
        kwargs = dict(common)
        if plan.quantization in ("4bit", "8bit") and hasattr(
                transformers, "BitsAndBytesConfig"):
            kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
                load_in_4bit=plan.quantization == "4bit",
                load_in_8bit=plan.quantization == "8bit")
        if plan.offload in ("model", "sequential"):
            kwargs["device_map"] = "auto"
        elif self.cfg.device != "cpu":
            kwargs["device_map"] = "cuda"
        model = model_cls.from_pretrained(spec.model_id, **kwargs)
        processor = None
        for name in ("AutoProcessor", "AutoTokenizer"):
            cls = getattr(transformers, name, None)
            if cls is not None:
                try:
                    processor = cls.from_pretrained(spec.model_id, **common)
                    break
                except Exception:
                    processor = None
        return {"model": model, "processor": processor, "spec": spec}

    def _load_unsloth(self, spec, plan):
        from unsloth import FastVisionModel  # lazy: solo qui
        model, tokenizer = FastVisionModel.from_pretrained(
            spec.model_id, load_in_4bit=plan.quantization == "4bit",
            load_in_8bit=plan.quantization == "8bit",
            local_files_only=not self.cfg.allow_download)
        if hasattr(FastVisionModel, "for_inference"):
            FastVisionModel.for_inference(model)
        return {"model": model, "processor": tokenizer, "spec": spec}

    def _ensure_backend(self, kind: str):
        """Backend se gia' caricato o auto_load; altrimenti None (fallback)."""
        if kind in self._backends:
            return self._backends[kind], None
        if self.cfg.auto_load:
            if self.load(kind):
                return self._backends[kind], None
            return None, f"caricamento fallito: {self.load_errors.get(kind)}"
        return None, None

    # -- immagine -------------------------------------------------------------
    def generate_image(self, prompt: str, negative_prompt: str = "",
                       width: int | None = None, height: int | None = None,
                       steps: int | None = None, seed: int | None = None,
                       output_path=None) -> dict:
        return self._image(prompt, (), negative_prompt, width, height,
                           steps, seed, output_path, edit=False)

    def edit_image(self, prompt: str, input_images, negative_prompt: str = "",
                   width: int | None = None, height: int | None = None,
                   steps: int | None = None, seed: int | None = None,
                   output_path=None) -> dict:
        if isinstance(input_images, (str, Path)):
            input_images = [input_images]
        inputs = [str(p) for p in input_images]
        if not inputs:
            raise ValueError("edit_image richiede almeno un'immagine input")
        missing = [p for p in inputs if not Path(p).expanduser().is_file()]
        if missing:
            raise FileNotFoundError(f"immagini input assenti: {missing}")
        return self._image(prompt, inputs, negative_prompt, width, height,
                           steps, seed, output_path, edit=True)

    def _image(self, prompt, inputs, negative, width, height, steps, seed,
               output_path, edit) -> dict:
        prompt = str(prompt or "").strip()
        if not prompt:
            raise ValueError("prompt vuoto")
        seed = self.cfg.seed if seed is None else seed
        spec = self.cfg.spec_for("image")
        plan = self.plan("image", width=width, height=height, steps=steps)
        backend, warning = self._ensure_backend("image")
        base = {"model": spec.model_id, "license": spec.license,
                "task": "edit" if edit else "generate", "plan": plan.to_dict(),
                "prompt": prompt, "seed": seed}
        if backend is None:
            pack = build_prompt_pack(prompt, spec, plan, negative, seed,
                                     inputs)
            saved = None
            if output_path:
                # Mai un'immagine finta: su disco va il pack JSON, e il
                # percorso restituito lo dichiara con l'estensione .json.
                target = Path(output_path).expanduser()
                if target.suffix.lower() != ".json":
                    target = target.with_suffix(".prompt.json")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(json.dumps(pack, indent=2,
                                             ensure_ascii=False) + "\n",
                                  encoding="utf-8")
                saved = str(target)
            return {**base, "ok": False, "backend": "prompt_pack_fallback",
                    "image": None, "image_path": None, "prompt_pack": pack,
                    "prompt_pack_path": saved,
                    "warning": warning or "nessun backend immagine "
                    "caricato: restituito prompt pack, nessuna immagine "
                    "generata"}
        method = _backend_method(
            backend, ("edit_image", "generate_image") if edit
            else ("generate_image",))
        if method is None:
            method = backend  # pipeline diffusers chiamabile
        kwargs = {"prompt": prompt, "negative_prompt": negative or None,
                  "width": plan.recommended_width or plan.width,
                  "height": plan.recommended_height or plan.height,
                  "num_inference_steps": plan.steps, "steps": plan.steps,
                  "guidance_scale": plan.guidance_scale, "seed": seed,
                  "image": inputs[0] if inputs else None,
                  "input_images": list(inputs) or None}
        result = _call_filtered(method, kwargs)
        image = result
        if hasattr(result, "images") and result.images:
            image = result.images[0]
        elif isinstance(result, (list, tuple)) and result:
            image = result[0]
        elif isinstance(result, dict):
            image = result.get("image") or result.get("image_path")
        saved = None
        if output_path and image is not None and hasattr(image, "save"):
            target = Path(output_path).expanduser()
            target.parent.mkdir(parents=True, exist_ok=True)
            image.save(str(target))
            saved = str(target)
        elif isinstance(image, (str, Path)):
            saved = str(image)
        return {**base, "ok": image is not None, "backend": "loaded",
                "image": image if saved is None else None,
                "image_path": saved, "prompt_pack": None,
                "warning": warning}

    # -- audio ------------------------------------------------------------------
    def analyze_audio(self, audio_path, prompt: str = "Descrivi questo audio.",
                      task: str = "describe") -> dict:
        kind = {"describe": "audio", "chat": "audio", "caption": "caption",
                "transcribe": "asr"}.get(task)
        if kind is None:
            raise ValueError(f"task audio sconosciuto: {task!r}")
        target = Path(audio_path).expanduser()
        if not target.is_file():
            raise FileNotFoundError(f"audio assente: {audio_path}")
        metadata = wav_metadata(target)
        spec = self.cfg.spec_for(kind)
        plan = self.plan(kind, audio_seconds=metadata.get("duration_s") or 30)
        backend, warning = self._ensure_backend(kind)
        base = {"model": spec.model_id, "task": task, "audio": str(target),
                "metadata": metadata, "plan": plan.to_dict()}
        if backend is None:
            return {**base, "ok": False, "backend": "wav_metadata_fallback",
                    "text": None, "transcript": None, "caption": None,
                    "warning": warning or "nessun backend audio caricato: "
                    "solo metadati WAV stdlib, nessuna trascrizione o "
                    "descrizione inventata"}
        method = _backend_method(backend, (
            "analyze_audio", "caption_audio", "transcribe",
            "generate_text"))
        if method is None and isinstance(backend, dict):
            method = _backend_method(backend.get("model"), ("generate",))
        if method is None:
            raise RuntimeError(f"backend {kind} senza metodo audio noto: "
                               "usa analyze_audio/transcribe/caption_audio")
        result = _call_filtered(method, {
            "audio_path": str(target), "audio": str(target),
            "prompt": prompt, "question": prompt, "task": task})
        text = result.get("text") if isinstance(result, dict) else result
        return {**base, "ok": text is not None, "backend": "loaded",
                "text": None if text is None else str(text),
                "transcript": str(text) if task == "transcribe"
                and text is not None else None,
                "caption": str(text) if task == "caption"
                and text is not None else None,
                "warning": warning}

    def transcribe(self, audio_path, prompt: str = "") -> dict:
        return self.analyze_audio(audio_path, prompt or "Trascrivi.",
                                  task="transcribe")

    def caption_audio(self, audio_path, prompt: str = "") -> dict:
        return self.analyze_audio(audio_path, prompt or "Caption.",
                                  task="caption")

    # -- TTS ----------------------------------------------------------------------
    def synthesize_speech(self, text: str, output_path=None, voice: str = "",
                          language: str = "",
                          reference_audio: str | None = None) -> dict:
        text = str(text or "").strip()
        if not text:
            raise ValueError("testo vuoto")
        if reference_audio and not Path(reference_audio).expanduser().is_file():
            raise FileNotFoundError(f"audio riferimento assente: "
                                    f"{reference_audio}")
        spec = self.cfg.spec_for("tts")
        plan = self.plan("tts")
        backend, warning = self._ensure_backend("tts")
        base = {"model": spec.model_id, "text": text, "plan": plan.to_dict()}
        if backend is None:
            pack = build_speech_pack(text, spec, plan, voice, language,
                                     reference_audio)
            saved = None
            if output_path and Path(output_path).suffix.lower() == ".json":
                target = Path(output_path).expanduser()
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(json.dumps(pack, indent=2,
                                             ensure_ascii=False) + "\n",
                                  encoding="utf-8")
                saved = str(target)
            return {**base, "ok": False, "backend": "speech_pack_fallback",
                    "audio_path": None, "speech_pack": pack,
                    "speech_pack_path": saved,
                    "warning": warning or "nessun backend TTS caricato: "
                    "restituito speech pack, nessun audio sintetizzato"
                    + (" (output .wav non scritto: sarebbe audio finto)"
                       if output_path and saved is None else "")}
        method = _backend_method(backend, ("synthesize_speech", "tts",
                                           "generate_speech"))
        if method is None:
            raise RuntimeError("backend tts senza metodo noto: usa "
                               "synthesize_speech/tts/generate_speech")
        result = _call_filtered(method, {
            "text": text, "voice": voice, "language": language,
            "reference_audio": reference_audio,
            "output_path": str(output_path) if output_path else None})
        saved = None
        if isinstance(result, dict):
            saved = result.get("audio_path") or result.get("path")
            result = result.get("audio", result)
        if isinstance(result, (bytes, bytearray)) and output_path:
            target = Path(output_path).expanduser()
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(bytes(result))
            saved = str(target)
        elif isinstance(result, (str, Path)):
            saved = str(result)
        return {**base, "ok": saved is not None, "backend": "loaded",
                "audio_path": saved, "speech_pack": None, "warning": warning}

    # -- fine-tuning (preparato, mai eseguito) -----------------------------------
    def prepare_finetune(self, lora: LoRAConfig | dict,
                         check_files: bool = True) -> dict:
        return prepare_finetune(self.cfg, lora, check_files=check_files)

    @staticmethod
    def validate_dataset(source, task: str = "image",
                         check_files: bool = True) -> dict:
        return validate_dataset_jsonl(source, task, check_files=check_files)
