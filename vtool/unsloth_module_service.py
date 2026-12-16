"""Servizio modelli Qwen via Unsloth (opzionale), con fallback onesto.

Principi, in ordine di importanza:

* **Nessun download automatico.** Unsloth e' importato in modo lazy solo
  dentro :meth:`UnslothQwenService.load`; ``generate()`` non carica nulla
  se ``auto_load`` e' falso (default). Quando il caricamento avviene e
  ``allow_download`` e' falso (default), al loader viene passato
  ``local_files_only=True`` e un eventuale rifiuto di quel kwarg NON viene
  aggirato ritentando senza: meglio un errore esplicito che un download
  a sorpresa di diversi GB.
* **Fallback dichiarato.** Senza backend caricato, ``generate()`` usa un
  estrattore locale deterministico (frasi del contesto piu' pertinenti
  alla domanda) e lo dichiara sia nel testo sia nei metadati. Non simula
  un LLM.
* **Stime, non misure.** Planner VRAM/RAM e token/sec sono modelli
  aritmetici con assunzioni esplicite e configurabili; ogni risultato
  porta ``is_measurement=False``. Lo speculative decoding e' un
  placeholder: ``active`` resta ``False`` anche con un draft model
  configurato, finche' non esiste un backend che lo esegua davvero.

Configurazione: default < dict "settings-like" < variabili d'ambiente
``VTOOL_*``. Modello di default ``Qwen/Qwen3-8B``; l'utente puo' definire
varianti proprie (id, parametri, architettura) nel dict o in JSON via
``VTOOL_QWEN_VARIANTS``.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import lzma
import math
import os
import re
import threading
import time
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path

DEFAULT_MODEL = "Qwen/Qwen3-8B"
QUANTIZATIONS = ("auto", "4bit", "8bit", "16bit")
COMPRESSIONS = ("zlib", "lzma", "none")
# Byte effettivi per parametro, scale/zero-point di quantizzazione inclusi
# (stima prudente, non il valore teorico bits/8).
_BYTES_PER_PARAM = {"4bit": 0.55, "8bit": 1.05, "16bit": 2.0}
_RUNTIME_OVERHEAD_GB = 0.6   # contesto CUDA, workspace, frammentazione
_USABLE_VRAM_FRACTION = 0.92  # margine sul totale dichiarato


@dataclass(frozen=True)
class ModelSpec:
    """Architettura (approssimata per le varianti note) di un modello Qwen.

    I valori servono al planner: se l'utente conosce quelli reali della
    propria variante puo' sovrascriverli; ``estimated=True`` segnala che
    sono stati dedotti dal nome e non da una scheda tecnica.
    """

    model_id: str
    params_b: float
    layers: int = 36
    hidden_size: int = 4096
    kv_heads: int = 8
    head_dim: int = 128
    max_context: int = 32768
    estimated: bool = False

    @classmethod
    def from_dict(cls, model_id: str, data: dict) -> "ModelSpec":
        """Costruisce da dict utente, ignorando chiavi ignote/invalide."""
        spec = _known_or_estimated(model_id)
        values = asdict(spec)
        for key in ("params_b", "layers", "hidden_size", "kv_heads",
                    "head_dim", "max_context"):
            try:
                if key in data and float(data[key]) > 0:
                    values[key] = (float(data[key]) if key == "params_b"
                                   else int(data[key]))
            except (TypeError, ValueError):
                continue
        values["model_id"] = str(data.get("id") or data.get("model_id")
                                 or model_id)
        values["estimated"] = bool(data.get("estimated", False))
        return cls(**values)


# Varianti Qwen3 note: (parametri B, layer, hidden). kv_heads/head_dim
# sono 8/128 per tutta la famiglia dense qui elencata.
_KNOWN = {
    "qwen/qwen3-0.6b": (0.6, 28, 1024),
    "qwen/qwen3-1.7b": (1.7, 28, 2048),
    "qwen/qwen3-4b": (4.0, 36, 2560),
    "qwen/qwen3-8b": (8.0, 36, 4096),
    "qwen/qwen3-14b": (14.0, 40, 5120),
    "qwen/qwen3-32b": (32.0, 64, 5120),
}


def _known_or_estimated(model_id: str) -> ModelSpec:
    key = model_id.strip().lower()
    # Accetta anche il solo nome variante ("Qwen3-4B") senza organizzazione.
    known = _KNOWN.get(key) or _KNOWN.get(f"qwen/{key}")
    if known:
        params, layers, hidden = known
        return ModelSpec(model_id, params, layers, hidden)
    match = re.search(r"(\d+(?:\.\d+)?)\s*b\b", key)
    params = float(match.group(1)) if match else 8.0
    # Architettura interpolata grossolanamente dalla taglia: dichiarata
    # stimata, l'utente puo' correggerla con una variante esplicita.
    layers = max(12, min(80, round(18 + 6 * math.log2(params + 1))))
    hidden = max(1024, min(8192, round(1024 * math.sqrt(params))))
    return ModelSpec(model_id, params, layers, hidden, estimated=True)


def resolve_model(model: str, variants: dict | None = None) -> ModelSpec:
    """Risolve nome/variante utente in :class:`ModelSpec`.

    ``variants``: ``{nome: {"id": ..., "params_b": ..., ...}}`` oppure
    ``{nome: "org/modello"}``. Una variante utente vince sempre sulla
    tabella nota, anche a parita' di nome.
    """
    model = (model or DEFAULT_MODEL).strip() or DEFAULT_MODEL
    if variants and model in variants:
        entry = variants[model]
        if isinstance(entry, str):
            return _known_or_estimated(entry)
        if isinstance(entry, dict):
            return ModelSpec.from_dict(model, entry)
    return _known_or_estimated(model)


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
class QwenServiceConfig:
    """Configurazione del servizio; costruibile da dict settings e/o env."""

    model: str = DEFAULT_MODEL
    draft_model: str | None = None
    variants: dict = field(default_factory=dict)
    quantization: str = "auto"          # auto | 4bit | 8bit | 16bit
    max_seq_len: int = 4096
    vram_gb: float = 8.0
    ram_gb: float = 16.0
    cpu_cores: int = 8
    gpu_bandwidth_gb_s: float = 300.0   # assunzione per la stima tok/s
    pcie_bandwidth_gb_s: float = 16.0   # assunzione per l'offload CPU
    cache_dir: str = "~/.vtool/cache/unsloth"
    cache_max_bytes: int = 512 * 1024 * 1024
    cache_ttl_s: float = 7 * 24 * 3600.0
    cache_compression: str = "zlib"     # zlib | lzma | none
    allow_download: bool = False
    auto_load: bool = False

    def spec(self) -> ModelSpec:
        return resolve_model(self.model, self.variants)

    def draft_spec(self) -> ModelSpec | None:
        if not self.draft_model:
            return None
        return resolve_model(self.draft_model, self.variants)

    @classmethod
    def from_settings(cls, settings: dict | None = None,
                      env: dict | None = None) -> "QwenServiceConfig":
        """Default < settings dict < env ``VTOOL_*`` (env vince)."""
        cfg = cls()
        if isinstance(settings, dict):
            # Accetta sia chiavi piatte sia una sezione annidata.
            flat = dict(settings)
            for section in ("unsloth", "qwen", "unsloth_qwen"):
                if isinstance(settings.get(section), dict):
                    flat.update(settings[section])
            cfg._apply(flat)
        cfg._apply_env(os.environ if env is None else env)
        return cfg

    # Chiavi settings accettate -> attributo.
    _KEYS = {
        "model": "model", "qwen_model": "model",
        "draft_model": "draft_model", "qwen_draft_model": "draft_model",
        "variants": "variants", "qwen_variants": "variants",
        "quantization": "quantization", "qwen_quantization": "quantization",
        "max_seq_len": "max_seq_len", "qwen_max_seq_len": "max_seq_len",
        "vram_gb": "vram_gb", "ram_gb": "ram_gb", "cpu_cores": "cpu_cores",
        "gpu_bandwidth_gb_s": "gpu_bandwidth_gb_s",
        "pcie_bandwidth_gb_s": "pcie_bandwidth_gb_s",
        "cache_dir": "cache_dir", "cache_max_bytes": "cache_max_bytes",
        "cache_max_mb": "cache_max_mb", "cache_ttl_s": "cache_ttl_s",
        "cache_compression": "cache_compression",
        "allow_download": "allow_download",
        "allow_model_download": "allow_download",
        "auto_load": "auto_load",
    }

    def _apply(self, data: dict) -> None:
        for key, value in data.items():
            attr = self._KEYS.get(str(key).strip().lower())
            if attr is None or value is None:
                continue
            if attr in ("model", "draft_model", "cache_dir"):
                if str(value).strip():
                    setattr(self, attr, str(value).strip())
            elif attr == "variants":
                if isinstance(value, dict):
                    self.variants = {str(k): v for k, v in value.items()}
            elif attr == "quantization":
                q = str(value).strip().lower().replace(" ", "")
                q = {"4": "4bit", "8": "8bit", "16": "16bit"}.get(q, q)
                if q in QUANTIZATIONS:
                    self.quantization = q
            elif attr == "cache_compression":
                if str(value).strip().lower() in COMPRESSIONS:
                    self.cache_compression = str(value).strip().lower()
            elif attr == "cache_max_mb":
                mb = _clamp(value, 1, 1024 * 1024, 512)
                self.cache_max_bytes = int(mb) * 1024 * 1024
            elif attr in ("allow_download", "auto_load"):
                setattr(self, attr, _as_bool(value, getattr(self, attr)))
            elif attr == "max_seq_len":
                self.max_seq_len = _clamp(value, 128, 262144, self.max_seq_len)
            elif attr == "cpu_cores":
                self.cpu_cores = _clamp(value, 1, 256, self.cpu_cores)
            elif attr == "cache_max_bytes":
                self.cache_max_bytes = _clamp(
                    value, 1024, 2**40, self.cache_max_bytes)
            else:  # float con clamp generico
                setattr(self, attr, _clamp(value, 0.1, 100000.0,
                                           getattr(self, attr)))

    def _apply_env(self, env: dict) -> None:
        mapping = {
            "VTOOL_QWEN_MODEL": "model",
            "VTOOL_QWEN_DRAFT_MODEL": "draft_model",
            "VTOOL_QWEN_QUANTIZATION": "quantization",
            "VTOOL_QWEN_MAX_SEQ_LEN": "max_seq_len",
            "VTOOL_VRAM_GB": "vram_gb", "VTOOL_RAM_GB": "ram_gb",
            "VTOOL_CPU_CORES": "cpu_cores",
            "VTOOL_GPU_BANDWIDTH_GB_S": "gpu_bandwidth_gb_s",
            "VTOOL_PCIE_BANDWIDTH_GB_S": "pcie_bandwidth_gb_s",
            "VTOOL_CACHE_DIR": "cache_dir",
            "VTOOL_CACHE_MAX_MB": "cache_max_mb",
            "VTOOL_CACHE_TTL_S": "cache_ttl_s",
            "VTOOL_CACHE_COMPRESSION": "cache_compression",
            "VTOOL_ALLOW_MODEL_DOWNLOAD": "allow_download",
            "VTOOL_QWEN_AUTO_LOAD": "auto_load",
        }
        self._apply({dst: env[src] for src, dst in mapping.items()
                     if env.get(src) not in (None, "")})
        raw = env.get("VTOOL_QWEN_VARIANTS")
        if raw:
            try:
                parsed = json.loads(raw)
            except ValueError:
                parsed = None  # JSON invalido: ignora, non indovinare
            if isinstance(parsed, dict):
                self._apply({"variants": parsed})


# --------------------------------------------------------------------------
# Cache SSD compressa: TTL, LRU (per mtime), checksum SHA-256 del payload.
# --------------------------------------------------------------------------

class CompressedSSDCache:
    """Cache su disco con compressione zlib/lzma, TTL ed eviction LRU.

    Formato file: una riga JSON di intestazione (codec, scadenza, SHA-256
    e lunghezza del payload originale) seguita dal payload compresso.
    Un checksum che non torna, un file troncato o scaduto valgono come
    miss e il file viene rimosso: mai restituire dati dubbi.
    """

    def __init__(self, directory, max_bytes: int = 512 * 1024 * 1024,
                 ttl_s: float = 7 * 24 * 3600.0, compression: str = "zlib",
                 clock=time.time):
        self.dir = Path(directory).expanduser()
        self.max_bytes = max(1024, int(max_bytes))
        self.ttl_s = max(0.0, float(ttl_s))
        self.compression = (compression if compression in COMPRESSIONS
                            else "zlib")
        self._clock = clock
        self._lock = threading.Lock()
        self.hits = self.misses = self.evictions = 0
        self.expired = self.corrupt = 0
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return self.dir / f"{digest}.cache"

    def _codec(self, data: bytes, compress: bool) -> bytes:
        if self.compression == "zlib":
            return zlib.compress(data, 6) if compress else zlib.decompress(data)
        if self.compression == "lzma":
            return lzma.compress(data) if compress else lzma.decompress(data)
        return data

    def put(self, key: str, value: bytes | str) -> bool:
        """Memorizza; ``False`` se la singola voce supera il budget."""
        raw = value.encode("utf-8") if isinstance(value, str) else bytes(value)
        header = {"codec": self.compression,
                  "expires": self._clock() + self.ttl_s,
                  "sha256": hashlib.sha256(raw).hexdigest(),
                  "raw_len": len(raw)}
        blob = (json.dumps(header).encode("utf-8") + b"\n"
                + self._codec(raw, True))
        if len(blob) > self.max_bytes:
            return False
        with self._lock:
            target = self._path(key)
            tmp = target.with_suffix(".tmp")
            tmp.write_bytes(blob)
            os.replace(tmp, target)
            now = self._clock()
            os.utime(target, (now, now))
            self._evict_locked(keep=target)
        return True

    def get(self, key: str) -> bytes | None:
        with self._lock:
            path = self._path(key)
            try:
                blob = path.read_bytes()
            except OSError:
                self.misses += 1
                return None
            try:
                head, _, payload = blob.partition(b"\n")
                header = json.loads(head.decode("utf-8"))
                if self._clock() >= float(header["expires"]):
                    self.expired += 1
                    path.unlink(missing_ok=True)
                    self.misses += 1
                    return None
                # Il codec e' quello scritto nel file, non quello attuale:
                # cambiare configurazione non invalida le voci esistenti.
                codec = header.get("codec", "none")
                raw = (zlib.decompress(payload) if codec == "zlib" else
                       lzma.decompress(payload) if codec == "lzma" else
                       payload)
                if (len(raw) != int(header["raw_len"]) or
                        hashlib.sha256(raw).hexdigest() != header["sha256"]):
                    raise ValueError("checksum")
            except (ValueError, KeyError, TypeError, zlib.error,
                    lzma.LZMAError, UnicodeDecodeError):
                self.corrupt += 1
                path.unlink(missing_ok=True)
                self.misses += 1
                return None
            now = self._clock()
            os.utime(path, (now, now))  # tocco LRU
            self.hits += 1
            return raw

    def put_json(self, key: str, value) -> bool:
        return self.put(key, json.dumps(value, ensure_ascii=False))

    def get_json(self, key: str):
        raw = self.get(key)
        if raw is None:
            return None
        try:
            return json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return None

    def _entries_locked(self) -> list[Path]:
        return sorted(self.dir.glob("*.cache"),
                      key=lambda p: p.stat().st_mtime)

    def _evict_locked(self, keep: Path | None = None) -> None:
        entries = self._entries_locked()
        total = sum(p.stat().st_size for p in entries)
        for path in entries:  # dal meno recente (LRU) in poi
            if total <= self.max_bytes:
                break
            if keep is not None and path == keep:
                continue
            total -= path.stat().st_size
            path.unlink(missing_ok=True)
            self.evictions += 1

    def prune(self) -> int:
        """Rimuove scaduti e applica il budget; ritorna le voci rimosse."""
        removed = 0
        with self._lock:
            now = self._clock()
            for path in list(self.dir.glob("*.cache")):
                try:
                    head = path.read_bytes().split(b"\n", 1)[0]
                    expires = float(json.loads(head)["expires"])
                except (OSError, ValueError, KeyError, TypeError):
                    expires = 0.0
                if now >= expires:
                    path.unlink(missing_ok=True)
                    self.expired += 1
                    removed += 1
            before = self.evictions
            self._evict_locked()
            return removed + (self.evictions - before)

    def stats(self) -> dict:
        with self._lock:
            entries = list(self.dir.glob("*.cache"))
            return {"dir": str(self.dir), "entries": len(entries),
                    "bytes": sum(p.stat().st_size for p in entries),
                    "max_bytes": self.max_bytes, "ttl_s": self.ttl_s,
                    "compression": self.compression, "hits": self.hits,
                    "misses": self.misses, "evictions": self.evictions,
                    "expired": self.expired, "corrupt": self.corrupt}


# --------------------------------------------------------------------------
# Planner GPU/CPU/RAM (modello aritmetico, tarato su 8 GB di VRAM).
# --------------------------------------------------------------------------

def weights_gb(spec: ModelSpec, quantization: str) -> float:
    return spec.params_b * _BYTES_PER_PARAM[quantization]


def kv_cache_bytes(spec: ModelSpec, seq_len: int, batch: int = 1,
                   kv_bits: int = 16) -> int:
    """KV cache: 2 (K e V) x layer x teste KV x head_dim x byte/valore."""
    per_token = 2 * spec.layers * spec.kv_heads * spec.head_dim
    return per_token * (kv_bits // 8) * max(1, seq_len) * max(1, batch)


def _activation_gb(spec: ModelSpec, seq_len: int, batch: int) -> float:
    # Buffer di attivazione stimato: ~4 tensori hidden in fp16 per token.
    return batch * seq_len * spec.hidden_size * 4 * 2 / 1e9


@dataclass
class InferencePlan:
    model: str
    quantization: str
    seq_len: int
    vram_gb: float
    weights_gb: float
    kv_cache_gb: float          # per sequenza, alla seq_len pianificata
    overhead_gb: float
    gpu_weights_gb: float
    cpu_offload_gb: float
    offload_layers: int
    recommended_batch: int
    max_batch_by_memory: int
    ram_needed_gb: float
    fits_vram: bool
    fits_ram: bool
    cpu_threads: int
    speculative_decoding: dict
    tokens_per_sec_estimate: dict
    warnings: list = field(default_factory=list)
    is_measurement: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def estimate_tokens_per_sec(cfg: QwenServiceConfig, spec: ModelSpec,
                            quantization: str, gpu_weights_gb: float,
                            cpu_offload_gb: float) -> dict:
    """Stima decode memory-bound: tempo/token ~= byte letti / banda.

    Modello, non misura: banda GPU/PCIe ed efficienza (0.45) sono
    assunzioni dichiarate e configurabili; l'intervallo low/high e'
    +-30% circa. Il prefill non viene stimato (compute-bound, dipende
    troppo dal kernel per un numero onesto senza benchmark).
    """
    efficiency = 0.45
    gpu_time = gpu_weights_gb / max(1.0, cfg.gpu_bandwidth_gb_s) / efficiency
    cpu_time = cpu_offload_gb / max(0.5, cfg.pcie_bandwidth_gb_s) / efficiency
    total = gpu_time + cpu_time
    mid = 1.0 / total if total > 0 else 0.0
    return {"decode_mid": round(mid, 1), "decode_low": round(mid * 0.7, 1),
            "decode_high": round(mid * 1.3, 1), "is_measurement": False,
            "method": "modello memory-bound: byte pesi/token / banda "
                      "effettiva; non e' un benchmark",
            "assumptions": {"gpu_bandwidth_gb_s": cfg.gpu_bandwidth_gb_s,
                            "pcie_bandwidth_gb_s": cfg.pcie_bandwidth_gb_s,
                            "efficiency": efficiency,
                            "quantization": quantization,
                            "offload_gb": round(cpu_offload_gb, 2)}}


def plan_inference(cfg: QwenServiceConfig, seq_len: int | None = None,
                   batch: int | None = None) -> InferencePlan:
    """Piano per la VRAM configurata (default 8 GB): quantizzazione,
    KV cache, batching, offload CPU/RAM, speculative placeholder."""
    spec = cfg.spec()
    seq = max(128, min(int(seq_len or cfg.max_seq_len), spec.max_context))
    usable = cfg.vram_gb * _USABLE_VRAM_FRACTION
    kv1 = kv_cache_bytes(spec, seq) / 1e9
    warnings: list[str] = []
    if spec.estimated:
        warnings.append("architettura stimata dal nome del modello: "
                        "definisci una variante per valori esatti")

    def fits(quant: str) -> bool:
        return (weights_gb(spec, quant) + kv1 + _activation_gb(spec, seq, 1)
                + _RUNTIME_OVERHEAD_GB <= usable)

    if cfg.quantization == "auto":
        # Qualita' prima: 16bit se ci sta, poi 8bit, poi 4bit.
        quant = next((q for q in ("16bit", "8bit", "4bit") if fits(q)),
                     "4bit")
        if not fits(quant):
            warnings.append("nemmeno 4bit entra in VRAM a questa seq_len: "
                            "serve offload CPU o seq_len minore")
    else:
        quant = cfg.quantization
        if not fits(quant):
            warnings.append(f"{quant} forzata non entra in "
                            f"{cfg.vram_gb:g} GB VRAM: offload necessario")

    weights = weights_gb(spec, quant)
    per_seq = kv1 + _activation_gb(spec, seq, 1)
    room = usable - _RUNTIME_OVERHEAD_GB - weights
    max_batch = int(room // per_seq) if per_seq > 0 else 1
    if max_batch >= 1:
        gpu_weights, offload, fits_vram = weights, 0.0, True
    else:
        # Offload: in GPU restano overhead + KV di una sequenza; il resto
        # dei pesi va in RAM e viene letto via PCIe a ogni token.
        gpu_weights = max(0.0, usable - _RUNTIME_OVERHEAD_GB - per_seq)
        offload = max(0.0, weights - gpu_weights)
        max_batch, fits_vram = 1, False
    recommended = max(1, min(batch or max_batch, max_batch, 32))
    if batch and batch > max_batch:
        warnings.append(f"batch richiesto {batch} > massimo stimato "
                        f"{max_batch}: ridotto")
    offload_layers = (math.ceil(offload / weights * spec.layers)
                      if offload > 0 and weights > 0 else 0)
    ram_needed = offload + 1.0 + (kv1 if offload > 0 else 0.0)
    fits_ram = ram_needed <= cfg.ram_gb
    if not fits_ram:
        warnings.append(f"RAM stimata necessaria {ram_needed:.1f} GB > "
                        f"{cfg.ram_gb:g} GB configurati")
    draft = cfg.draft_spec()
    speculative = {
        "enabled": False, "active": False, "placeholder": True,
        "draft_model": draft.model_id if draft else None,
        "reason": ("nessun draft model configurato: speculative decoding "
                   "non attivo" if draft is None else
                   "draft model configurato ma nessun backend lo esegue "
                   "ancora: placeholder, non attivo"),
    }
    return InferencePlan(
        model=spec.model_id, quantization=quant, seq_len=seq,
        vram_gb=cfg.vram_gb, weights_gb=round(weights, 3),
        kv_cache_gb=round(kv1, 3), overhead_gb=_RUNTIME_OVERHEAD_GB,
        gpu_weights_gb=round(gpu_weights, 3),
        cpu_offload_gb=round(offload, 3), offload_layers=offload_layers,
        recommended_batch=recommended, max_batch_by_memory=max_batch,
        ram_needed_gb=round(ram_needed, 2), fits_vram=fits_vram,
        fits_ram=fits_ram,
        cpu_threads=max(1, min(cfg.cpu_cores, 16)) if offload > 0 else 1,
        speculative_decoding=speculative,
        tokens_per_sec_estimate=estimate_tokens_per_sec(
            cfg, spec, quant, gpu_weights, offload),
        warnings=warnings)


# --------------------------------------------------------------------------
# Fallback estrattivo locale (nessun LLM: selezione di frasi pertinenti).
# --------------------------------------------------------------------------

_STOP = set("il lo la i gli le un uno una di a da in con su per tra fra e o "
            "che del della dei delle nel nella al alla è sono come più "
            "the a an of to in and or is are what which who how".split())
_SENTENCE = re.compile(r"[^.!?\n]+[.!?]?")
_WORD = re.compile(r"[a-zàèéìòù0-9]+")


def _keywords(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower())
            if len(w) > 2 and w not in _STOP}


def extractive_answer(prompt: str, context: str | list | None = None,
                      max_sentences: int = 3) -> str:
    """Frasi del contesto piu' pertinenti alla domanda, in ordine originale.

    Punteggio: copertura delle keyword della domanda, normalizzata per
    lunghezza. Senza contesto non inventa nulla: lo dichiara.
    """
    docs = ([context] if isinstance(context, str) else
            [str(d) for d in context] if context else [])
    sentences = [s.strip() for doc in docs
                 for s in _SENTENCE.findall(doc) if len(s.strip()) > 15]
    header = "[fallback estrattivo locale — nessun LLM attivo]\n"
    if not sentences:
        return (header + "Contesto assente o troppo breve: impossibile "
                "estrarre una risposta. Carica un modello con load() "
                "oppure passa un contesto a generate().")
    wanted = _keywords(prompt)
    scored = []
    for idx, sentence in enumerate(sentences):
        words = _keywords(sentence)
        overlap = len(wanted & words)
        score = overlap / math.sqrt(max(1, len(words))) if wanted else 0.0
        scored.append((score, idx, sentence))
    best = sorted(scored, reverse=True)[:max(1, max_sentences)]
    if best and best[0][0] == 0:
        best = scored[:max(1, max_sentences)]  # nessuna pertinenza: inizio
    chosen = [s for _, _, s in sorted(best, key=lambda item: item[1])]
    return header + " ".join(chosen)


# --------------------------------------------------------------------------
# Servizio.
# --------------------------------------------------------------------------

class UnslothQwenService:
    """Servizio Qwen: backend Unsloth opzionale, cache, planner, fallback.

    ``loader`` iniettabile per i test: ``loader(cfg, plan) -> backend``,
    dove il backend e' un oggetto con ``generate(prompt, max_new_tokens,
    temperature) -> str`` oppure la coppia ``(model, tokenizer)`` reale
    restituita da Unsloth.
    """

    def __init__(self, config: QwenServiceConfig | None = None,
                 settings: dict | None = None, env: dict | None = None,
                 cache: CompressedSSDCache | None = None, loader=None):
        self.cfg = config or QwenServiceConfig.from_settings(settings, env)
        self.cache = cache or CompressedSSDCache(
            self.cfg.cache_dir, self.cfg.cache_max_bytes,
            self.cfg.cache_ttl_s, self.cfg.cache_compression)
        self._loader = loader
        self._backend = None
        self.load_error: str | None = None

    # -- stato / planner ---------------------------------------------------
    def plan(self, seq_len: int | None = None,
             batch: int | None = None) -> InferencePlan:
        return plan_inference(self.cfg, seq_len, batch)

    def unsloth_available(self) -> bool:
        """Presenza del pacchetto senza importarlo (niente effetti)."""
        if self._loader is not None:
            return True
        try:
            return importlib.util.find_spec("unsloth") is not None
        except (ImportError, ValueError):
            return False

    def status(self) -> dict:
        plan = self.plan()
        return {"model": self.cfg.spec().model_id,
                "draft_model": self.cfg.draft_model,
                "unsloth_available": self.unsloth_available(),
                "backend_loaded": self._backend is not None,
                "load_error": self.load_error,
                "allow_download": self.cfg.allow_download,
                "auto_load": self.cfg.auto_load,
                "fallback": "extractive" if self._backend is None else None,
                "quantization_planned": plan.quantization,
                "fits_vram": plan.fits_vram,
                "speculative_decoding": plan.speculative_decoding,
                "tokens_per_sec_estimate": plan.tokens_per_sec_estimate,
                "cache": self.cache.stats()}

    # -- caricamento lazy ----------------------------------------------------
    def load(self) -> bool:
        """Carica il backend (unico punto che importa Unsloth).

        Ritorna ``False`` con ``load_error`` esplicito se Unsloth manca o
        il modello non e' gia' in locale e i download sono vietati.
        """
        if self._backend is not None:
            return True
        plan = self.plan()
        try:
            backend = (self._loader(self.cfg, plan) if self._loader
                       else self._load_unsloth(plan))
        except Exception as exc:  # ImportError, OSError HF, TypeError...
            self.load_error = f"{type(exc).__name__}: {exc}"
            if not self.cfg.allow_download:
                self.load_error += (" (download automatico disabilitato: "
                                    "modello assente in locale o kwarg "
                                    "local_files_only non supportato)")
            return False
        if backend is None:
            self.load_error = "loader ha restituito None"
            return False
        self._backend, self.load_error = backend, None
        return True

    def _load_unsloth(self, plan: InferencePlan):
        from unsloth import FastLanguageModel  # lazy: solo qui

        kwargs = {"model_name": self.cfg.spec().model_id,
                  "max_seq_length": plan.seq_len,
                  "load_in_4bit": plan.quantization == "4bit",
                  "load_in_8bit": plan.quantization == "8bit",
                  "local_files_only": not self.cfg.allow_download}
        # Nessun retry senza local_files_only: vedi docstring del modulo.
        model, tokenizer = FastLanguageModel.from_pretrained(**kwargs)
        if hasattr(FastLanguageModel, "for_inference"):
            FastLanguageModel.for_inference(model)
        return (model, tokenizer)

    def unload(self) -> None:
        self._backend = None

    # -- generazione ---------------------------------------------------------
    def generate(self, prompt: str, context: str | list | None = None,
                 max_new_tokens: int = 256, temperature: float = 0.7,
                 use_cache: bool = True) -> dict:
        """Genera col backend se caricato, altrimenti fallback estrattivo.

        Non carica mai il modello da sola salvo ``auto_load=True``; non
        scarica mai nulla salvo ``allow_download=True`` impostato
        esplicitamente dall'utente.
        """
        prompt = str(prompt or "").strip()
        if not prompt:
            raise ValueError("prompt vuoto")
        max_new_tokens = max(1, min(8192, int(max_new_tokens)))
        warning = None
        if self._backend is None and self.cfg.auto_load:
            if not self.load():
                warning = f"caricamento fallito: {self.load_error}"
        mode = "unsloth" if self._backend is not None else "extractive"
        key = json.dumps({"model": self.cfg.spec().model_id, "mode": mode,
                          "prompt": prompt, "context": context,
                          "max_new_tokens": max_new_tokens,
                          "temperature": temperature},
                         ensure_ascii=False, sort_keys=True, default=str)
        if use_cache:
            cached = self.cache.get_json(key)
            if isinstance(cached, dict) and "text" in cached:
                return {**cached, "cached": True}
        if self._backend is not None:
            text = self._run_backend(prompt, context, max_new_tokens,
                                     temperature)
            backend_name = "unsloth"
        else:
            text = extractive_answer(prompt, context)
            backend_name = "extractive_fallback"
            warning = warning or ("nessun backend caricato: risposta "
                                  "estrattiva locale, non generata da un LLM")
        result = {"text": text, "backend": backend_name,
                  "model": self.cfg.spec().model_id, "cached": False,
                  "warning": warning,
                  "tokens_per_sec_estimate":
                      self.plan().tokens_per_sec_estimate}
        if use_cache:
            self.cache.put_json(key, result)
        return result

    def _run_backend(self, prompt, context, max_new_tokens, temperature):
        full = prompt
        if context:
            docs = context if isinstance(context, str) else "\n".join(
                str(d) for d in context)
            full = f"Contesto:\n{docs}\n\nDomanda: {prompt}"
        backend = self._backend
        if hasattr(backend, "generate") and not isinstance(backend, tuple):
            return str(backend.generate(
                full, max_new_tokens=max_new_tokens,
                temperature=temperature))
        model, tokenizer = backend  # coppia reale Unsloth/HF
        inputs = tokenizer(full, return_tensors="pt")
        device = getattr(model, "device", None)
        if device is not None and hasattr(inputs, "to"):
            inputs = inputs.to(device)
        output = model.generate(
            **inputs, max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else None)
        prompt_len = inputs["input_ids"].shape[-1]
        return tokenizer.decode(output[0][prompt_len:],
                                skip_special_tokens=True)
