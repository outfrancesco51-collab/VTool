"""Analisi video MP4 locale: frame, aggregazione, ricerca, chat.

Equivalente video di ``vtool.lens``: l'utente carica un MP4 (bytes o
percorso), il modulo estrae frame in modo adattivo, li analizza uno a
uno e aggrega testo/oggetti/scena in una descrizione onesta, con
candidati di reverse search e un chatbot che risponde *solo* dai dati
raccolti. Tutto gira in locale: nessuna rete viene usata da questo
modulo (la reverse search accetta candidati o una ``search_fn``
iniettata dal chiamante).

Estrazione frame, in ordine di preferenza (``backend="auto"``):

1. **OpenCV** importato lazy, solo se presente: scansione frame-by-frame
   con hash percettivo (dHash 64 bit su grigio 9x8) e campionamento
   adattivo sui cambi scena.
2. **ffmpeg** via ``subprocess`` (argv list, mai shell), solo se il
   binario e' presente: estrazione JPEG a fps calcolato, poi la stessa
   selezione adattiva sugli hash dei frame estratti.
3. **Fallback stdlib**: parsing delle box MP4 (``ftyp``/``moov``/
   ``mvhd``/``trak``/``tkhd``/``mdhd``/``hdlr``/``stsd``/``stsz``/
   ``stts``) per i soli metadati. Nessun pixel, nessuna invenzione:
   il risultato dichiara ``backend="metadata"`` e confidenza bassa.

Analisi per frame: ``vtool.lens.analyze_image`` se disponibile (o un
``lens_analyzer`` iniettato per i test) e, se presente,
``vtool.frame_search`` (``analyze_frame`` oppure ``search_from_frame``
solo quando ci sono candidati/``search_fn`` da passargli, cosi' non
parte mai una ricerca di rete implicita). Un ``frame_search_fn``
iniettato ha la precedenza.

Modello open-weight locale (Qwen, Gemma, variante abliterated scelta
dall'utente...): qui vive **solo il nome in configurazione**
(``VTOOL_VIDEO_MODEL`` e alias), letto da env. Nessun download, nessun
import pesante: il caricamento avviene solo se il chiamante fornisce
esplicitamente un ``loader`` a :func:`load_local_model`.

PRIVACY — NESSUNA IDENTIFICAZIONE DI PERSONE
--------------------------------------------
Come ``lens``: niente riconoscimento facciale, niente embedding,
niente nomi. I volti sono solo contati come presenza generica e
qualsiasi campo di identita'/biometria restituito da un analizzatore
esterno viene rimosso ricorsivamente prima di entrare nel risultato.
La reverse search restituisce *candidati da verificare*, mai una
fonte "confermata" e mai l'identita' di chi appare nel video.

Dipendenze obbligatorie: solo stdlib. OpenCV, ffmpeg, Pillow e
``frame_search`` sono opzionali e rilevati senza importarli a vuoto.
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.util
import inspect
import io
import math
import os
import re
import shutil
import struct
import subprocess
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

PRIVACY_NOTICE = (
    "Nessuna identificazione di persone: i volti, se rilevati, sono "
    "solo contati come presenza generica. Nessun riconoscimento "
    "facciale, nessun embedding, nessuna coordinata GPS.")

# Campi che un analizzatore esterno non deve mai far entrare nel risultato.
_IDENTITY_KEYS = frozenset({
    "name", "identity", "person_id", "person_name", "face_id",
    "embedding", "embeddings", "template", "biometric", "age",
    "gender", "ethnicity", "race", "emotion", "gps", "latitude",
    "longitude", "lat", "lon", "lng", "location"})

_MP4_BRANDS = frozenset({
    "isom", "iso2", "iso3", "iso4", "iso5", "iso6", "avc1", "mp41",
    "mp42", "dash", "mmp4", "MSNV", "NDAS", "NDSC", "NDSH", "NDSM",
    "NDSP", "NDSS", "NDXC", "NDXH", "NDXM", "NDXP", "NDXS", "3gp4",
    "3gp5", "3g2a", "M4V ", "M4P ", "mp4v", "F4V ", "F4P "})
_TRACK_TYPES = {"vide": "video", "soun": "audio", "text": "subtitle",
                "subt": "subtitle", "sbtl": "subtitle", "hint": "hint",
                "meta": "metadata", "tmcd": "timecode"}
_CONTAINER_BOXES = frozenset({
    "moov", "trak", "mdia", "minf", "stbl", "edts", "dinf", "mvex",
    "moof", "traf", "udta", "meta"})
_STOPWORDS = frozenset("""
il lo la i gli le un uno una di a da in con su per tra fra e o ma che
del della dei delle nel nella sul sulla al alla ai alle è sono come
the a an of to in on and or is are with for at by from this that it
""".split())


class VideoError(ValueError):
    """Errore di validazione/estrazione con codice macchina ``code``."""

    def __init__(self, message: str, code: str = "invalid_video"):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class VideoLimits:
    """Limiti upload/analisi: oltre questi il video viene rifiutato."""

    max_bytes: int = 200 * 1024 * 1024     # 200 MiB
    max_duration_s: float = 6 * 3600.0     # 6 ore dichiarate nei metadati
    max_dimension: int = 7680              # lato massimo (8K) in px
    max_frames: int = 120                  # frame analizzati al massimo
    max_scanned_frames: int = 200_000      # tetto scansione OpenCV
    max_text_chars: int = 50_000


DEFAULT_LIMITS = VideoLimits()


# ----------------------------------------------------------------------
# Modello open-weight locale: solo nome in config, lazy, mai download
# ----------------------------------------------------------------------
@dataclass
class LocalModelConfig:
    """Nome/configurazione del modello locale scelto dall'utente.

    Accetta qualsiasi nome open-weight (Qwen, Gemma, una variante
    abliterated scelta dall'utente, altro): qui e' solo una stringa.
    ``allow_download`` e' sempre ``False`` e ``loaded`` resta ``False``
    finche' il chiamante non carica esplicitamente con un suo loader.
    """

    name: str | None = None
    backend: str = "transformers"
    local_path: str | None = None
    allow_download: bool = False
    lazy: bool = True
    loaded: bool = False

    @property
    def configured(self) -> bool:
        return bool(self.name and str(self.name).strip())

    @property
    def family(self) -> str:
        low = (self.name or "").lower()
        if "qwen" in low:
            return "qwen"
        if "gemma" in low:
            return "gemma"
        if "llama" in low:
            return "llama"
        if "mistral" in low or "mixtral" in low:
            return "mistral"
        return "other" if self.configured else "none"

    @property
    def variant(self) -> str | None:
        low = (self.name or "").lower()
        if "abliterated" in low or "abliteration" in low:
            return "abliterated"
        if "instruct" in low:
            return "instruct"
        if "vl" in low or "vision" in low or "omni" in low:
            return "vision"
        return None

    def to_dict(self) -> dict:
        return {
            "name": self.name, "configured": self.configured,
            "family": self.family, "variant": self.variant,
            "backend": self.backend, "local_path": self.local_path,
            "allow_download": False, "lazy": True, "loaded": self.loaded,
            "note": ("solo nome in configurazione: nessun download e "
                     "nessun caricamento automatico; il modello si "
                     "carica solo con load_local_model(loader=...) "
                     "fornito dal chiamante"
                     if self.configured else
                     "nessun modello configurato: imposta "
                     "VTOOL_VIDEO_MODEL con il nome scelto (es. un "
                     "Qwen/Gemma vision o una variante abliterated)"),
        }

    @classmethod
    def from_env(cls, env: dict | None = None) -> "LocalModelConfig":
        """Legge la config da env (``VTOOL_VIDEO_MODEL`` e alias)."""
        env = os.environ if env is None else env
        name = next((env[k].strip() for k in (
            "VTOOL_VIDEO_MODEL", "VTOOL_LOCAL_VIDEO_MODEL",
            "VTOOL_LOCAL_MODEL", "VTOOL_VISION_MODEL")
            if env.get(k) and env[k].strip()), None)
        backend = (env.get("VTOOL_VIDEO_MODEL_BACKEND")
                   or env.get("VTOOL_LOCAL_MODEL_BACKEND")
                   or "transformers").strip() or "transformers"
        local_path = (env.get("VTOOL_VIDEO_MODEL_PATH")
                      or env.get("VTOOL_LOCAL_MODEL_PATH") or None)
        return cls(name=name, backend=backend,
                   local_path=local_path.strip() if local_path else None)

    @classmethod
    def coerce(cls, value, env: dict | None = None) -> "LocalModelConfig":
        if isinstance(value, cls):
            return value
        if isinstance(value, str) and value.strip():
            cfg = cls.from_env(env)
            cfg.name = value.strip()
            return cfg
        if isinstance(value, dict):
            cfg = cls.from_env(env)
            for key in ("name", "model", "model_id", "backend",
                        "local_path", "path"):
                if value.get(key):
                    attr = {"model": "name", "model_id": "name",
                            "path": "local_path"}.get(key, key)
                    setattr(cfg, attr, str(value[key]).strip())
            return cfg
        return cls.from_env(env)


# Alias comodo per chi integra.
ModelConfig = LocalModelConfig


def load_local_model(config=None, *, loader=None, env: dict | None = None):
    """Carica il modello locale SOLO tramite un ``loader`` del chiamante.

    Senza loader non importa nulla e non scarica nulla: restituisce un
    dict che dichiara ``loaded=False``. Con loader, lo chiama lazy con
    la config (o il solo nome, se la sua firma accetta un argomento).
    """
    cfg = LocalModelConfig.coerce(config, env=env)
    if not cfg.configured:
        return {"loaded": False, "config": cfg.to_dict(),
                "note": "nessun modello configurato (VTOOL_VIDEO_MODEL)"}
    if loader is None:
        return {"loaded": False, "config": cfg.to_dict(),
                "note": "nessun loader fornito: modello non caricato e "
                        "nessun download tentato (scelta deliberata)"}
    try:
        params = [p for p in inspect.signature(loader).parameters.values()
                  if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
        backend = loader(cfg) if len(params) != 1 or _wants_config(loader) \
            else loader(cfg.name)
    except Exception as exc:
        return {"loaded": False, "config": cfg.to_dict(),
                "error": f"{type(exc).__name__}: {exc}"}
    cfg.loaded = backend is not None
    return {"loaded": cfg.loaded, "backend": backend,
            "config": cfg.to_dict()}


def _wants_config(func) -> bool:
    try:
        names = list(inspect.signature(func).parameters)
    except (TypeError, ValueError):
        return True
    return bool(names) and names[0] in ("config", "cfg", "model_config")


def available(env: dict | None = None) -> dict:
    """Stato dipendenze opzionali, senza importare quelle pesanti."""
    def _spec(name):
        try:
            return importlib.util.find_spec(name) is not None
        except (ImportError, ValueError):
            return False
    return {
        "opencv": _spec("cv2"),
        "ffmpeg": shutil.which("ffmpeg") is not None,
        "pil": _spec("PIL"),
        "lens": _spec("vtool.lens") or _spec("lens"),
        "frame_search": _spec("vtool.frame_search"),
        "local_model": LocalModelConfig.from_env(env).to_dict(),
        "privacy": PRIVACY_NOTICE,
    }


# ----------------------------------------------------------------------
# Parsing box MP4 (stdlib): metadati onesti senza decodificare pixel
# ----------------------------------------------------------------------
def _iter_boxes(data: bytes, start: int, end: int, warnings: list,
                depth: int = 0):
    """Itera le box in ``data[start:end]`` in modo difensivo."""
    pos = start
    while pos + 8 <= end:
        size32 = struct.unpack(">I", data[pos:pos + 4])[0]
        box_type = data[pos + 4:pos + 8].decode("latin-1")
        header = 8
        if size32 == 1:                       # largesize a 64 bit
            if pos + 16 > end:
                warnings.append(f"box {box_type} troncata (largesize)")
                return
            size = struct.unpack(">Q", data[pos + 8:pos + 16])[0]
            header = 16
        elif size32 == 0:                     # fino a fine file/contenitore
            size = end - pos
        else:
            size = size32
        if size < header:
            warnings.append(f"box {box_type} con size invalida {size}")
            return
        box_end = min(end, pos + size)
        if pos + size > end:
            warnings.append(f"box {box_type} troncata: dichiarati "
                            f"{size} byte, disponibili {end - pos}")
        yield {"type": box_type, "start": pos, "size": size,
               "header": header, "payload": pos + header,
               "end": box_end, "depth": depth}
        if box_end <= pos:                    # mai loop infiniti
            return
        pos = box_end


def _find_box(data, start, end, box_type, warnings):
    for box in _iter_boxes(data, start, end, warnings):
        if box["type"] == box_type:
            return box
    return None


def _mp4_time(raw: int):
    """Secondi dal 1904 (epoch MP4) -> ISO UTC, o None se implausibile."""
    if not raw:
        return None
    try:
        moment = datetime(1904, 1, 1, tzinfo=timezone.utc) \
            + timedelta(seconds=raw)
    except (OverflowError, ValueError):
        return None
    if not (1970 <= moment.year <= 2100):
        return None
    return moment.isoformat()


def _parse_mvhd_mdhd(data, box, warnings):
    """mvhd/mdhd: timescale, durata, date. Versioni 0 e 1."""
    out = {}
    payload, end = box["payload"], box["end"]
    if end - payload < 4:
        warnings.append(f"box {box['type']} troppo corta")
        return out
    version = data[payload]
    try:
        if version == 1 and end - payload >= 32:
            created, modified = struct.unpack(
                ">QQ", data[payload + 4:payload + 20])
            timescale, duration = struct.unpack(
                ">IQ", data[payload + 20:payload + 32])
            lang_at = payload + 32
        elif version == 0 and end - payload >= 20:
            created, modified, timescale, duration = struct.unpack(
                ">IIII", data[payload + 4:payload + 20])
            lang_at = payload + 20
        else:
            warnings.append(f"{box['type']} versione {version} "
                            "non supportata o box corta")
            return out
    except struct.error:
        warnings.append(f"{box['type']} illeggibile")
        return out
    out.update(timescale=timescale or None,
               duration_units=duration,
               duration_s=(round(duration / timescale, 3)
                           if timescale else None),
               created_at=_mp4_time(created),
               modified_at=_mp4_time(modified))
    if box["type"] == "mdhd" and end - lang_at >= 2:
        packed = struct.unpack(">H", data[lang_at:lang_at + 2])[0]
        chars = [chr(((packed >> shift) & 0x1F) + 0x60)
                 for shift in (10, 5, 0)]
        lang = "".join(c for c in chars if "a" <= c <= "z")
        if len(lang) == 3 and lang != "und":
            out["language"] = lang
    return out


def _parse_tkhd(data, box):
    """tkhd: id traccia, durata, larghezza/altezza (fixed 16.16)."""
    out = {}
    payload, end = box["payload"], box["end"]
    if end - payload < 4:
        return out
    version = data[payload]
    flags = int.from_bytes(data[payload + 1:payload + 4], "big")
    out["enabled"] = bool(flags & 0x1)
    try:
        if version == 1 and end - payload >= 36:
            out["track_id"] = struct.unpack(
                ">I", data[payload + 20:payload + 24])[0]
            out["duration_units"] = struct.unpack(
                ">Q", data[payload + 28:payload + 36])[0]
        elif version == 0 and end - payload >= 24:
            out["track_id"] = struct.unpack(
                ">I", data[payload + 12:payload + 16])[0]
            out["duration_units"] = struct.unpack(
                ">I", data[payload + 20:payload + 24])[0]
        if end - payload >= 8:                # width/height: ultimi 8 byte
            width, height = struct.unpack(">II", data[end - 8:end])
            out["width"] = round(width / 65536.0, 2) or None
            out["height"] = round(height / 65536.0, 2) or None
    except struct.error:
        pass
    return out


def _parse_stsd(data, box):
    """stsd: codec della prima entry e dimensioni video se presenti."""
    out = {}
    payload, end = box["payload"], box["end"]
    if end - payload < 16:
        return out
    count = struct.unpack(">I", data[payload + 4:payload + 8])[0]
    out["sample_entries"] = count
    entry = payload + 8
    if count and entry + 8 <= end:
        out["codec"] = data[entry + 4:entry + 8].decode(
            "latin-1").strip() or None
        # VisualSampleEntry: width/height a offset 32 dall'entry.
        if entry + 36 <= end:
            width, height = struct.unpack(
                ">HH", data[entry + 32:entry + 36])
            if width and height:
                out["width"], out["height"] = width, height
    return out


def _parse_track(data, trak, warnings) -> dict:
    track = {"type": "unknown", "handler": None, "codec": None,
             "width": None, "height": None, "duration_s": None,
             "sample_count": None, "keyframe_count": None}
    for box in _iter_boxes(data, trak["payload"], trak["end"], warnings):
        if box["type"] == "tkhd":
            track.update({k: v for k, v in _parse_tkhd(data, box).items()
                          if v is not None})
        elif box["type"] == "mdia":
            for sub in _iter_boxes(data, box["payload"], box["end"],
                                   warnings):
                if sub["type"] == "mdhd":
                    track.update({k: v for k, v in
                                  _parse_mvhd_mdhd(data, sub,
                                                   warnings).items()
                                  if v is not None})
                elif sub["type"] == "hdlr" and \
                        sub["end"] - sub["payload"] >= 12:
                    handler = data[sub["payload"] + 8:
                                   sub["payload"] + 12].decode("latin-1")
                    track["handler"] = handler
                    track["type"] = _TRACK_TYPES.get(handler, handler)
                elif sub["type"] == "minf":
                    stbl = _find_box(data, sub["payload"], sub["end"],
                                     "stbl", warnings)
                    if stbl:
                        _parse_stbl(data, stbl, track, warnings)
    if track.get("sample_count") and track.get("duration_s"):
        track["fps_estimate"] = round(
            track["sample_count"] / track["duration_s"], 3)
    return track


def _parse_stbl(data, stbl, track, warnings) -> None:
    for box in _iter_boxes(data, stbl["payload"], stbl["end"], warnings):
        payload, end = box["payload"], box["end"]
        if box["type"] == "stsd":
            info = _parse_stsd(data, box)
            for key in ("codec", "sample_entries"):
                if info.get(key) is not None:
                    track[key] = info[key]
            if info.get("width") and not track.get("width"):
                track["width"], track["height"] = info["width"], \
                    info["height"]
        elif box["type"] == "stsz" and end - payload >= 12:
            track["sample_count"] = struct.unpack(
                ">I", data[payload + 8:payload + 12])[0]
        elif box["type"] == "stss" and end - payload >= 8:
            track["keyframe_count"] = struct.unpack(
                ">I", data[payload + 4:payload + 8])[0]
        elif box["type"] == "stts" and end - payload >= 8:
            entries = struct.unpack(">I", data[payload + 4:payload + 8])[0]
            total = 0
            pos = payload + 8
            for _ in range(min(entries, (end - pos) // 8)):
                count = struct.unpack(">I", data[pos:pos + 4])[0]
                total += count
                pos += 8
            if total and not track.get("sample_count"):
                track["sample_count"] = total


def parse_mp4_metadata(data: bytes) -> dict:
    """Metadati MP4 da box parsing stdlib (nessun pixel decodificato).

    Restituisce brand, durata, tracce (tipo/codec/dimensioni/campioni),
    presenza di ``mdat``, ``faststart`` (moov prima di mdat) e warning
    per box troncate. Non solleva su file strani: dichiara cosa manca.
    """
    data = bytes(data or b"")
    warnings: list[str] = []
    meta = {"format": "unknown", "bytes": len(data), "major_brand": None,
            "minor_version": None, "compatible_brands": [],
            "duration_s": None, "timescale": None, "width": None,
            "height": None, "tracks": [], "boxes": [],
            "has_mdat": False, "has_moov": False, "faststart": False,
            "created_at": None, "modified_at": None, "warnings": warnings}
    if len(data) < 8:
        warnings.append("file troppo corto per contenere box MP4")
        return meta
    top = list(_iter_boxes(data, 0, len(data), warnings))
    meta["boxes"] = [{"type": b["type"], "size": b["size"]} for b in top]
    types = [b["type"] for b in top]
    meta["has_mdat"] = "mdat" in types
    meta["has_moov"] = "moov" in types
    if meta["has_moov"] and meta["has_mdat"]:
        meta["faststart"] = types.index("moov") < types.index("mdat")
    ftyp = next((b for b in top if b["type"] == "ftyp"), None)
    if ftyp and ftyp["end"] - ftyp["payload"] >= 8:
        payload = ftyp["payload"]
        meta["major_brand"] = data[payload:payload + 4].decode("latin-1")
        meta["minor_version"] = struct.unpack(
            ">I", data[payload + 4:payload + 8])[0]
        brands = []
        for pos in range(payload + 8, ftyp["end"] - 3, 4):
            brands.append(data[pos:pos + 4].decode("latin-1"))
        meta["compatible_brands"] = brands
        if meta["major_brand"] in _MP4_BRANDS or \
                _MP4_BRANDS.intersection(brands):
            meta["format"] = "mp4"
    moov = next((b for b in top if b["type"] == "moov"), None)
    if moov:
        for box in _iter_boxes(data, moov["payload"], moov["end"],
                               warnings):
            if box["type"] == "mvhd":
                info = _parse_mvhd_mdhd(data, box, warnings)
                for key in ("duration_s", "timescale", "created_at",
                            "modified_at"):
                    if info.get(key) is not None:
                        meta[key] = info[key]
            elif box["type"] == "trak":
                meta["tracks"].append(_parse_track(data, box, warnings))
    video = next((t for t in meta["tracks"] if t["type"] == "video"),
                 None)
    if video:
        meta["width"] = int(video["width"]) if video.get("width") else None
        meta["height"] = int(video["height"]) \
            if video.get("height") else None
        meta["video_codec"] = video.get("codec")
        meta["fps_estimate"] = video.get("fps_estimate")
    if meta["duration_s"] is None:
        durations = [t["duration_s"] for t in meta["tracks"]
                     if t.get("duration_s")]
        meta["duration_s"] = max(durations) if durations else None
    if meta["duration_s"]:
        meta["bitrate_bps"] = round(len(data) * 8 / meta["duration_s"])
    meta["audio_tracks"] = sum(1 for t in meta["tracks"]
                               if t["type"] == "audio")
    meta["subtitle_tracks"] = sum(1 for t in meta["tracks"]
                                  if t["type"] == "subtitle")
    if not meta["has_moov"]:
        warnings.append("box moov assente: metadati non disponibili")
    if not meta["has_mdat"]:
        warnings.append("box mdat assente: nessun dato media nel file")
    return meta


# Alias descrittivi.
parse_mp4_boxes = parse_mp4_metadata
mp4_metadata = parse_mp4_metadata


def sniff_mp4(data: bytes) -> bool:
    """True se i magic byte/box dicono MP4 (mai l'estensione)."""
    if not data or len(data) < 12:
        return False
    if data[4:8] != b"ftyp":
        return False
    major = data[8:12].decode("latin-1")
    if major in _MP4_BRANDS:
        return True
    size = struct.unpack(">I", data[:4])[0]
    if 16 <= size <= len(data):
        brands = [data[p:p + 4].decode("latin-1")
                  for p in range(16, min(size, len(data)) - 3, 4)]
        return bool(_MP4_BRANDS.intersection(brands))
    return False


# ----------------------------------------------------------------------
# Upload: bytes o percorso, validazione dai magic byte/box
# ----------------------------------------------------------------------
def _read_source(source, limits: VideoLimits) -> tuple[bytes, str | None]:
    """Normalizza bytes | percorso in (bytes, filename), con limiti."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        data = bytes(source)
        if len(data) > limits.max_bytes:
            raise VideoError(
                f"file troppo grande: {len(data)} byte > "
                f"{limits.max_bytes}", code="too_large")
        return data, None
    if source is None:
        raise VideoError("nessun video fornito", code="empty")
    path = Path(source).expanduser()
    if not path.is_file():
        raise VideoError(f"file non trovato: {path}", code="not_found")
    if path.stat().st_size > limits.max_bytes:
        raise VideoError(
            f"file troppo grande: {path.stat().st_size} byte > "
            f"{limits.max_bytes}", code="too_large")
    return path.read_bytes(), path.name


def validate_upload(source, filename: str | None = None,
                    limits: VideoLimits = DEFAULT_LIMITS) -> dict:
    """Valida un upload MP4 (bytes o percorso); VideoError se rifiutato.

    Il formato viene da ``ftyp``/brand, mai dall'estensione: un nome
    ``.mp4`` su dati non-MP4 viene rifiutato, un MP4 con estensione
    strana viene accettato e segnalato (``extension_mismatch``).
    """
    if isinstance(source, (bytes, bytearray, memoryview)):
        data, name = bytes(source), filename
        if len(data) > limits.max_bytes:
            raise VideoError(
                f"file troppo grande: {len(data)} byte > "
                f"{limits.max_bytes}", code="too_large")
    else:
        data, name = _read_source(source, limits)
        name = filename or name
    if not data:
        raise VideoError("file vuoto", code="empty")
    if not sniff_mp4(data):
        raise VideoError(
            "formato non supportato: atteso MP4 (box ftyp con brand "
            "MP4), i magic byte dicono altro",
            code="unsupported_format")
    meta = parse_mp4_metadata(data)
    if not meta["has_moov"]:
        raise VideoError("MP4 senza box moov: metadati illeggibili",
                         code="missing_moov")
    duration = meta.get("duration_s")
    if duration and duration > limits.max_duration_s:
        raise VideoError(
            f"durata dichiarata {duration:.0f}s oltre il limite "
            f"{limits.max_duration_s:.0f}s", code="duration_too_long")
    for side in ("width", "height"):
        if meta.get(side) and meta[side] > limits.max_dimension:
            raise VideoError(
                f"{side} oltre il limite {limits.max_dimension}px: "
                f"{meta[side]}", code="dimension_too_large")
    declared = Path(name).suffix.lower() if name else None
    return {"ok": True, "format": "mp4", "bytes": len(data),
            "filename": name, "declared_extension": declared,
            "extension_mismatch": bool(declared and declared != ".mp4"),
            "sha256": hashlib.sha256(data).hexdigest(),
            "metadata": meta,
            "limits": asdict(limits)}


validate_video_upload = validate_upload


# ----------------------------------------------------------------------
# Hash percettivo e selezione adattiva (cambi scena)
# ----------------------------------------------------------------------
def dhash_from_gray(rows) -> str | None:
    """dHash 64 bit da una matrice di grigi (almeno 9x8)."""
    try:
        matrix = [[int(v) for v in row] for row in rows]
    except (TypeError, ValueError):
        return None
    if len(matrix) < 8 or any(len(r) < 9 for r in matrix[:8]):
        return None
    bits = "".join("1" if matrix[y][x] > matrix[y][x + 1] else "0"
                   for y in range(8) for x in range(8))
    return f"{int(bits, 2):016x}"


def frame_hash(data: bytes) -> dict:
    """Hash di un frame immagine: dHash via Pillow lazy, o SHA-256.

    Senza Pillow l'hash e' crittografico (``kind="sha256"``): utile
    per i duplicati esatti, NON per i cambi scena — e lo dichiara.
    """
    if not data:
        return {"dhash": None, "kind": None}
    try:
        from PIL import Image
    except ImportError:
        return {"dhash": hashlib.sha256(data).hexdigest()[:16],
                "kind": "sha256"}
    try:
        with Image.open(io.BytesIO(data)) as img:
            small = img.convert("L").resize((9, 8))
            pixels = list(small.getdata())
            # Colore medio: il dHash da solo non vede un taglio tra
            # due tinte piatte (stesso hash, scena diversa).
            mean_rgb = list(img.convert("RGB").resize((1, 1))
                            .getdata()[0])
        rows = [pixels[y * 9:(y + 1) * 9] for y in range(8)]
        return {"dhash": dhash_from_gray(rows), "kind": "dhash",
                "mean_rgb": mean_rgb}
    except Exception:
        return {"dhash": hashlib.sha256(data).hexdigest()[:16],
                "kind": "sha256"}


def hamming_distance(hash_a, hash_b) -> int | None:
    """Bit diversi tra due hash hex della stessa lunghezza, o None."""
    if not hash_a or not hash_b:
        return None
    try:
        a, b = int(str(hash_a), 16), int(str(hash_b), 16)
    except (TypeError, ValueError):
        return None
    if len(str(hash_a)) != len(str(hash_b)):
        return None
    return bin(a ^ b).count("1")


def _color_distance(rgb_a, rgb_b) -> float | None:
    """Distanza euclidea RGB (0..~441) tra due colori medi, o None."""
    try:
        if not rgb_a or not rgb_b or len(rgb_a) < 3 or len(rgb_b) < 3:
            return None
        return math.dist([float(c) for c in rgb_a[:3]],
                         [float(c) for c in rgb_b[:3]])
    except (TypeError, ValueError):
        return None


# Soglia colore: un taglio tra tinte piatte diverse supera ~90.
_COLOR_SCENE_THRESHOLD = 90.0


def _scene_distance(frame_a: dict, frame_b: dict) -> float | None:
    """Forza cambio scena in [0,1]: max(dHash/64, colore medio)."""
    scores = []
    if frame_a.get("hash_kind", "dhash") == "dhash" and \
            frame_b.get("hash_kind", "dhash") == "dhash":
        distance = hamming_distance(frame_a.get("dhash"),
                                    frame_b.get("dhash"))
        if distance is not None:
            scores.append(distance / 64.0)
    color = _color_distance(frame_a.get("mean_rgb"),
                            frame_b.get("mean_rgb"))
    if color is not None:
        scores.append(min(1.0, color / 300.0))
    return max(scores) if scores else None


def _annotate_scenes(frames: list[dict], scene_threshold: int) -> list[dict]:
    """Assegna scene_id/score confrontando ogni frame col precedente."""
    scene_id = 0
    previous = None
    for index, frame in enumerate(frames):
        frame["index"] = index
        if index == 0:
            frame.update(scene_id=0, scene_change=True,
                         scene_change_score=None,
                         scene_reason="primo frame")
        else:
            distance = hamming_distance(
                previous.get("dhash"), frame.get("dhash")) \
                if previous.get("hash_kind", "dhash") == "dhash" and \
                frame.get("hash_kind", "dhash") == "dhash" else None
            color = _color_distance(previous.get("mean_rgb"),
                                    frame.get("mean_rgb"))
            if distance is None and color is None:
                frame.update(scene_id=scene_id, scene_change=False,
                             scene_change_score=None,
                             scene_reason="hash percettivo non "
                                          "disponibile")
            else:
                changed = bool(
                    (distance is not None
                     and distance >= scene_threshold)
                    or (color is not None
                        and color >= _COLOR_SCENE_THRESHOLD))
                if changed:
                    scene_id += 1
                score = _scene_distance(previous, frame)
                frame.update(
                    scene_id=scene_id, scene_change=changed,
                    scene_change_score=round(score, 4)
                    if score is not None else None,
                    scene_reason=(
                        f"dHash distance {distance}/64 (soglia "
                        f"{scene_threshold})"
                        + (f", colore medio distance {color:.0f} "
                           f"(soglia {_COLOR_SCENE_THRESHOLD:.0f})"
                           if color is not None else "")))
        previous = frame
    return frames


def select_adaptive_frames(frames, max_frames: int = 24,
                           scene_threshold: int = 12,
                           duration_s: float | None = None) -> list[dict]:
    """Seleziona al massimo ``max_frames`` frame in modo adattivo.

    Primo e ultimo frame sono sempre tenuti; gli altri vengono scelti
    per forza del cambio scena (distanza dHash dai vicini) e per
    copertura temporale (buchi lunghi pesano), con una separazione
    minima morbida cosi' un singolo taglio non monopolizza la selezione.
    Deterministico: a parita' di punteggio vince il timestamp minore.
    """
    pool = sorted((dict(f) for f in frames or []),
                  key=lambda f: (f.get("timestamp_s") is None,
                                 f.get("timestamp_s") or 0.0))
    max_frames = max(1, int(max_frames))
    if len(pool) <= max_frames:
        return _annotate_scenes(pool, scene_threshold)
    if max_frames == 1:
        return _annotate_scenes([pool[0]], scene_threshold)
    span = duration_s or max(
        (f.get("timestamp_s") or 0.0) for f in pool) or 1.0
    min_gap = span / (max_frames * 2.5)

    def strength(i: int) -> float:
        dists = []
        for j in (i - 1, i + 1):
            if 0 <= j < len(pool):
                score = _scene_distance(pool[i], pool[j])
                if score is not None:
                    dists.append(score)
        return max(dists) if dists else 0.0

    chosen = {0, len(pool) - 1}
    while len(chosen) < max_frames:
        best, best_score = None, -1.0
        ordered = sorted(chosen)
        for i in range(1, len(pool) - 1):
            if i in chosen:
                continue
            ts = pool[i].get("timestamp_s") or 0.0
            nearest = min(abs(ts - (pool[j].get("timestamp_s") or 0.0))
                          for j in ordered)
            # Copertura: premia i frame lontani da quelli gia' scelti.
            coverage = min(1.0, nearest / (span / max_frames)) \
                if span else 0.0
            score = strength(i) * 1.6 + coverage * 0.7
            if nearest < min_gap and strength(i) < 0.45:
                score *= 0.25          # troppo vicino, salvo taglio netto
            if score > best_score:
                best, best_score = i, score
        if best is None:
            break
        chosen.add(best)
    selected = [pool[i] for i in sorted(chosen)]
    return _annotate_scenes(selected, scene_threshold)


detect_scene_changes = select_adaptive_frames


def _normalize_frame(raw, position: int) -> dict | None:
    """Normalizza un frame da estrattore esterno in dict interno."""
    if raw is None:
        return None
    if isinstance(raw, (bytes, bytearray, memoryview)):
        frame = {"data": bytes(raw), "timestamp_s": None}
    elif isinstance(raw, (tuple, list)) and len(raw) >= 2:
        first, second = raw[0], raw[1]
        if isinstance(first, (bytes, bytearray)):
            frame = {"data": bytes(first), "timestamp_s": second}
        else:
            frame = {"data": bytes(second), "timestamp_s": first}
    elif isinstance(raw, dict):
        data = next((raw[k] for k in ("data", "bytes", "image_bytes",
                                       "jpeg", "png", "frame")
                     if isinstance(raw.get(k),
                                   (bytes, bytearray, memoryview))), None)
        frame = {"data": bytes(data) if data is not None else None,
                 "timestamp_s": next(
                     (raw[k] for k in ("timestamp_s", "timestamp", "time_s",
                                       "time", "seconds")
                      if raw.get(k) is not None), None),
                 "width": raw.get("width"), "height": raw.get("height"),
                 "dhash": raw.get("dhash")
                 or (raw.get("phash") or {}).get("dhash")
                 if isinstance(raw.get("phash"), dict)
                 else raw.get("dhash"),
                 "hash_kind": raw.get("hash_kind", "dhash")}
        if raw.get("frame_index") is not None:
            frame["frame_index"] = raw["frame_index"]
        if raw.get("timestamp_estimated"):
            frame["timestamp_estimated"] = True
    else:
        return None
    try:
        frame["timestamp_s"] = round(float(frame["timestamp_s"]), 3) \
            if frame.get("timestamp_s") is not None else None
    except (TypeError, ValueError):
        frame["timestamp_s"] = None
    if isinstance(raw, dict) and raw.get("mean_rgb"):
        frame["mean_rgb"] = list(raw["mean_rgb"])[:3]
    if frame.get("data") and (not frame.get("dhash")
                              or not frame.get("mean_rgb")):
        hashed = frame_hash(frame["data"])
        if not frame.get("dhash"):
            frame["dhash"] = hashed["dhash"]
            frame["hash_kind"] = hashed["kind"]
        if hashed.get("mean_rgb") and not frame.get("mean_rgb"):
            frame["mean_rgb"] = hashed["mean_rgb"]
    frame.setdefault("hash_kind", "dhash" if frame.get("dhash") else None)
    frame["source_index"] = position
    return frame


# ----------------------------------------------------------------------
# Estrazione frame: OpenCV lazy -> ffmpeg subprocess -> metadati stdlib
# ----------------------------------------------------------------------
def _extract_injected(frame_extractor, data: bytes, meta: dict) -> list:
    """Estrattore iniettato: ``fn(data, metadata)`` o ``fn(data)``."""
    try:
        params = [p for p in inspect.signature(frame_extractor)
                  .parameters.values()
                  if p.kind in (p.POSITIONAL_ONLY,
                                p.POSITIONAL_OR_KEYWORD, p.VAR_POSITIONAL)]
        raw = frame_extractor(data, meta) if len(params) >= 2 \
            else frame_extractor(data)
    except TypeError:
        raw = frame_extractor(data)
    if isinstance(raw, dict):
        raw = raw.get("frames") or []
    return list(raw or [])


def _gray_rows(frame, cv2) -> list | None:
    """Matrice 9x8 di grigi da un frame OpenCV (o lista annidata)."""
    try:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (9, 8))
    except Exception:
        small = frame
    if hasattr(small, "tolist"):
        small = small.tolist()
    if isinstance(small, (list, tuple)) and small and \
            isinstance(small[0], (list, tuple)):
        return [[int(v[0]) if isinstance(v, (list, tuple)) else int(v)
                 for v in row] for row in small]
    return None


def _encode_jpeg(frame, cv2) -> bytes | None:
    try:
        ok, buffer = cv2.imencode(".jpg", frame)
    except Exception:
        return None
    if not ok or buffer is None:
        return None
    if hasattr(buffer, "tobytes"):
        return buffer.tobytes()
    if isinstance(buffer, (bytes, bytearray)):
        return bytes(buffer)
    try:
        return bytes(buffer)
    except (TypeError, ValueError):
        return None


def _mean_rgb(frame):
    """Colore medio RGB da un frame OpenCV BGR (numpy o liste)."""
    try:
        if hasattr(frame, "mean"):
            means = frame.mean(axis=(0, 1))
            values = means.tolist() if hasattr(means, "tolist") \
                else list(means)
            if len(values) >= 3:            # BGR -> RGB
                return [round(float(values[2])), round(float(values[1])),
                        round(float(values[0]))]
            return [round(float(values[0]))] * 3
        if isinstance(frame, (list, tuple)) and frame and \
                isinstance(frame[0], (list, tuple)):
            flat = [v for row in frame for v in row]
            if flat and isinstance(flat[0], (list, tuple)):
                return [round(sum(float(px[c]) for px in flat)
                              / len(flat)) for c in (2, 1, 0)]
            if flat:
                mean = round(sum(float(v) for v in flat) / len(flat))
                return [mean, mean, mean]
    except (TypeError, ValueError, IndexError, ZeroDivisionError):
        return None
    return None


def _extract_opencv(data: bytes, meta: dict, *, max_frames: int,
                    scene_threshold: int, limits: VideoLimits) -> dict:
    """Scansione frame-by-frame con OpenCV (import lazy, solo qui)."""
    import cv2  # lazy: mai importato se il backend non viene usato

    with tempfile.TemporaryDirectory(prefix="vtool-video-") as tmp:
        path = Path(tmp) / "upload.mp4"
        path.write_bytes(data)
        capture = cv2.VideoCapture(str(path))
        try:
            if not capture.isOpened():
                raise VideoError("OpenCV non riesce ad aprire il video",
                                 code="decode_failed")
            fps = capture.get(cv2.CAP_PROP_FPS) or 0
            total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            duration = meta.get("duration_s") or \
                (total / fps if fps and total else None)
            # Candidati: primo frame, cambi scena, e copertura minima.
            max_gap = (duration / max_frames) if duration else 2.0
            min_gap = min(0.25, max_gap / 2) if max_gap else 0.25
            pool_cap = max_frames * 4
            candidates, scanned = [], 0
            last_hash, last_ts, last_rgb = None, None, None
            while scanned < limits.max_scanned_frames:
                ok, frame = capture.read()
                if not ok or frame is None:
                    break
                ts = scanned / fps if fps else float(scanned)
                rows = _gray_rows(frame, cv2)
                digest = dhash_from_gray(rows) if rows else None
                mean_rgb = _mean_rgb(frame)
                distance = hamming_distance(last_hash, digest)
                color = _color_distance(last_rgb, mean_rgb)
                scene_cut = bool(
                    (distance is not None
                     and distance >= scene_threshold)
                    or (color is not None
                        and color >= _COLOR_SCENE_THRESHOLD))
                keep = (
                    not candidates
                    or (scene_cut and ts - (last_ts or 0) >= min_gap)
                    or (last_ts is not None and ts - last_ts >= max_gap))
                if keep and len(candidates) < pool_cap:
                    encoded = _encode_jpeg(frame, cv2)
                    if encoded:
                        candidates.append({
                            "data": encoded, "timestamp_s": round(ts, 3),
                            "frame_index": scanned, "dhash": digest,
                            "hash_kind": "dhash" if digest else None,
                            "mean_rgb": mean_rgb})
                        last_hash, last_ts, last_rgb = digest, ts, mean_rgb
                scanned += 1
        finally:
            capture.release()
    return {"candidates": candidates, "scanned_frames": scanned,
            "fps": round(fps, 3) if fps else None,
            "frame_count": total or None}


def _extract_ffmpeg(data: bytes, meta: dict, *, max_frames: int,
                    sample_fps: float | None, timeout_s: float) -> dict:
    """Estrazione JPEG via ffmpeg subprocess (argv, mai shell)."""
    binary = shutil.which("ffmpeg")
    if not binary:
        raise VideoError("ffmpeg non presente nel PATH",
                         code="ffmpeg_missing")
    duration = meta.get("duration_s") or 0
    pool = max_frames * 4
    if sample_fps:
        fps_filter = max(0.01, min(30.0, float(sample_fps)))
    elif duration:
        fps_filter = max(0.05, min(2.0, pool / duration))
    else:
        fps_filter = 1.0
    with tempfile.TemporaryDirectory(prefix="vtool-video-") as tmp:
        src = Path(tmp) / "upload.mp4"
        src.write_bytes(data)
        pattern = str(Path(tmp) / "frame_%05d.jpg")
        command = [binary, "-hide_banner", "-loglevel", "error",
                   "-i", str(src),
                   "-vf", f"fps={fps_filter:.4f},"
                          "scale='min(640,iw)':-2",
                   "-frames:v", str(pool), "-q:v", "3", pattern]
        try:
            proc = subprocess.run(command, capture_output=True,
                                  timeout=timeout_s, check=False)
        except subprocess.TimeoutExpired as exc:
            raise VideoError(
                f"ffmpeg oltre il timeout di {timeout_s:.0f}s",
                code="ffmpeg_timeout") from exc
        except OSError as exc:
            raise VideoError(f"ffmpeg non eseguibile: {exc}",
                             code="ffmpeg_missing") from exc
        files = sorted(Path(tmp).glob("frame_*.jpg"))
        if proc.returncode != 0 and not files:
            detail = (proc.stderr or b"").decode(
                "utf-8", "replace").strip()[-300:]
            raise VideoError(f"ffmpeg fallito: {detail or 'errore'}",
                             code="decode_failed")
        candidates = []
        for i, file in enumerate(files):
            blob = file.read_bytes()
            hashed = frame_hash(blob)
            candidates.append({
                "data": blob,
                # Timestamp stimato dal filtro fps, dichiarato tale.
                "timestamp_s": round(i / fps_filter, 3),
                "timestamp_estimated": True,
                "dhash": hashed["dhash"], "hash_kind": hashed["kind"],
                "mean_rgb": hashed.get("mean_rgb")})
    return {"candidates": candidates, "scanned_frames": None,
            "fps_filter": round(fps_filter, 4)}


def extract_frames(source, *, max_frames: int = 24,
                   sample_fps: float | None = None,
                   scene_threshold: int = 12, backend: str = "auto",
                   frame_extractor=None, timeout_s: float = 120.0,
                   limits: VideoLimits = DEFAULT_LIMITS,
                   include_bytes: bool = True) -> dict:
    """Estrae frame adattivi da un MP4 (bytes o percorso).

    ``backend``: ``auto`` (OpenCV lazy -> ffmpeg -> metadati),
    ``opencv``, ``ffmpeg``, ``metadata`` (solo box parsing stdlib,
    zero frame) o ``injected`` con ``frame_extractor``. In ``auto``
    un backend che fallisce lascia un warning e si passa al successivo;
    un backend esplicito che fallisce solleva :class:`VideoError`.
    """
    info = validate_upload(source, limits=limits)
    data, _ = _read_source(source, limits)
    meta = info["metadata"]
    max_frames = max(1, min(int(max_frames), limits.max_frames))
    scene_threshold = max(1, min(64, int(scene_threshold)))
    warnings: list[str] = []
    used, raw, extra = None, [], {}

    if frame_extractor is not None or backend == "injected":
        if frame_extractor is None:
            raise VideoError("backend injected senza frame_extractor",
                             code="no_extractor")
        raw = _extract_injected(frame_extractor, data, meta)
        used = "injected"
    elif backend == "metadata":
        used = "metadata"
    elif backend in ("auto", "opencv", "ffmpeg"):
        attempts = ("opencv", "ffmpeg") if backend == "auto" \
            else (backend,)
        for attempt in attempts:
            try:
                if attempt == "opencv":
                    extra = _extract_opencv(
                        data, meta, max_frames=max_frames,
                        scene_threshold=scene_threshold, limits=limits)
                else:
                    extra = _extract_ffmpeg(
                        data, meta, max_frames=max_frames,
                        sample_fps=sample_fps, timeout_s=timeout_s)
            except ImportError:
                warnings.append("OpenCV assente: provo il backend "
                                "successivo")
                if backend == "opencv":
                    raise VideoError("OpenCV non installato",
                                     code="opencv_missing") from None
                continue
            except VideoError as exc:
                warnings.append(f"backend {attempt}: {exc}")
                if backend != "auto":
                    raise
                continue
            raw = extra.pop("candidates", [])
            used = attempt
            break
        if used is None:
            used = "metadata"
            warnings.append("nessun decoder disponibile: fallback "
                            "metadati MP4 (stdlib), nessun frame")
    else:
        raise VideoError(f"backend sconosciuto: {backend!r}",
                         code="bad_backend")

    normalized = [f for i, r in enumerate(raw)
                  if (f := _normalize_frame(r, i)) is not None]
    # Timestamp mancanti: distribuiti sulla durata dichiarata, stimati.
    duration = meta.get("duration_s")
    for i, frame in enumerate(normalized):
        if frame.get("timestamp_s") is None:
            frame["timestamp_s"] = round(
                duration * i / max(1, len(normalized)), 3) \
                if duration else float(i)
            frame["timestamp_estimated"] = True
    selected = select_adaptive_frames(
        normalized, max_frames=max_frames,
        scene_threshold=scene_threshold, duration_s=duration)
    frames = []
    for frame in selected:
        entry = {k: v for k, v in frame.items() if k != "data"}
        entry["bytes"] = len(frame["data"]) if frame.get("data") else 0
        if include_bytes:
            entry["data"] = frame.get("data")
        frames.append(entry)
    return {"backend": used, "frames": frames,
            "candidate_frames": len(normalized),
            "scene_count": (max((f["scene_id"] for f in frames),
                                default=-1) + 1),
            "metadata": meta, "upload": {k: v for k, v in info.items()
                                         if k != "metadata"},
            "warnings": warnings, **extra,
            "note": ("solo metadati da box parsing stdlib: nessun "
                     "frame decodificato" if used == "metadata" else
                     "campionamento adattivo su dHash (cambi scena) "
                     "+ copertura temporale")}


# ----------------------------------------------------------------------
# Analisi per frame: lens / frame_search se presenti, identita' rimossa
# ----------------------------------------------------------------------
def _strip_identity(value):
    """Rimuove ricorsivamente campi di identita'/biometria/GPS."""
    if isinstance(value, dict):
        return {k: _strip_identity(v) for k, v in value.items()
                if str(k).lower() not in _IDENTITY_KEYS}
    if isinstance(value, (list, tuple)):
        return [_strip_identity(v) for v in value]
    if isinstance(value, (bytes, bytearray)):
        return f"<{len(value)} byte>"
    return value


def _call_flexible(func, *args, **kwargs):
    """Chiama ``func`` con gli argomenti che la sua firma accetta."""
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return func(*args, **kwargs)
    if any(p.kind is inspect.Parameter.VAR_KEYWORD
           for p in params.values()):
        return func(*args, **kwargs)
    positional = [p for p in params.values()
                  if p.kind in (p.POSITIONAL_ONLY,
                                p.POSITIONAL_OR_KEYWORD)]
    if any(p.kind is inspect.Parameter.VAR_POSITIONAL
           for p in params.values()):
        chosen = list(args)
    else:
        chosen = list(args[:len(positional)])
    accepted = {k: v for k, v in kwargs.items() if k in params}
    return func(*chosen, **accepted)


def _frame_search_module():
    """Importa ``vtool.frame_search`` se esiste, altrimenti None."""
    try:
        if importlib.util.find_spec("vtool.frame_search") is None:
            return None
        return importlib.import_module("vtool.frame_search")
    except (ImportError, ValueError):
        try:
            return importlib.import_module(".frame_search", __package__)
        except (ImportError, ValueError):
            return None


def _normalize_frame_analysis(raw, frame: dict, source: str) -> dict:
    """Normalizza l'output di lens/frame_search/iniettato."""
    raw = _strip_identity(raw) if isinstance(raw, dict) else {}
    ocr = raw.get("ocr") if isinstance(raw.get("ocr"), dict) else {}
    text = (ocr.get("text") or raw.get("text") or raw.get("ocr_text")
            or "")
    scene = raw.get("scene") if isinstance(raw.get("scene"), dict) else {}
    if not scene and raw.get("scene_label"):
        scene = {"label": raw["scene_label"], "tags": []}
    objects = []
    for item in raw.get("objects") or raw.get("detections") or []:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label") or item.get("class")
                    or item.get("category") or "").strip().lower()
        if not label:
            continue
        confidence = item.get("confidence", item.get("score"))
        try:
            confidence = round(max(0.0, min(1.0, float(confidence))), 4) \
                if confidence is not None else None
        except (TypeError, ValueError):
            confidence = None
        objects.append({"label": label, "confidence": confidence,
                        "box": item.get("box")})
    faces = raw.get("faces") or []
    face_count = raw.get("face_count")
    if face_count is None:
        face_count = len(faces) if isinstance(faces, list) else 0
    return {
        "index": frame.get("index"), "timestamp_s": frame.get("timestamp_s"),
        "scene_id": frame.get("scene_id"),
        "scene_change": bool(frame.get("scene_change")),
        "dhash": frame.get("dhash"), "hash_kind": frame.get("hash_kind"),
        "source": source, "available": bool(raw.get("available", True)),
        "summary": raw.get("summary") or "",
        "colors": raw.get("colors") or [],
        "objects": objects,
        "face_count": int(face_count or 0),   # solo presenza, mai chi
        "text": str(text).strip(),
        "scene": scene,
        "search_queries": raw.get("search_queries") or [],
        "brightness": raw.get("brightness"),
        "sharpness": raw.get("sharpness"),
    }


def analyze_frame(frame: dict, *, lens_analyzer=None,
                  frame_search_fn=None, use_lens: bool = True,
                  use_frame_search: bool = True, ocr: bool = False,
                  detector=None, face_detector=None,
                  candidates=None, search_fn=None) -> dict:
    """Analizza un singolo frame con lens/frame_search se presenti.

    Priorita': ``lens_analyzer`` iniettato > ``vtool.lens`` >
    ``frame_search_fn`` iniettato > ``vtool.frame_search``. Di
    frame_search si usa ``analyze_frame`` se esiste; ``search_from_frame``
    viene chiamato solo se gli si possono passare candidati/search_fn
    (mai una ricerca di rete implicita). Senza analizzatori il frame
    resta con i soli hash/timestamp e ``available=False`` dichiarato.
    """
    data = frame.get("data")
    errors = {}
    if lens_analyzer is not None and data:
        try:
            raw = _call_flexible(lens_analyzer, data, frame)
            return _normalize_frame_analysis(raw, frame, "injected_lens")
        except Exception as exc:
            errors["lens_analyzer"] = f"{type(exc).__name__}: {exc}"
    if use_lens and data:
        try:
            from . import lens as _lens
            raw = _lens.analyze_image(
                data, ocr=ocr, detector=detector,
                face_detector=face_detector)
            return _normalize_frame_analysis(raw, frame, "lens")
        except ImportError:
            errors["lens"] = "vtool.lens non disponibile"
        except Exception as exc:
            errors["lens"] = f"{type(exc).__name__}: {exc}"
    if frame_search_fn is not None:
        try:
            raw = _call_flexible(frame_search_fn, frame, data,
                                 candidates=candidates, search_fn=search_fn)
            if isinstance(raw, dict) and raw:
                return _normalize_frame_analysis(
                    raw, frame, "injected_frame_search")
        except Exception as exc:
            errors["frame_search_fn"] = f"{type(exc).__name__}: {exc}"
    if use_frame_search:
        module = _frame_search_module()
        if module is not None:
            analyze_fn = getattr(module, "analyze_frame", None)
            search_fn_mod = getattr(module, "search_from_frame", None)
            try:
                if callable(analyze_fn) and data:
                    raw = _call_flexible(analyze_fn, data, frame,
                                         candidates=candidates,
                                         search_fn=search_fn)
                    if isinstance(raw, dict) and raw:
                        return _normalize_frame_analysis(
                            raw, frame, "frame_search")
                elif callable(search_fn_mod) and \
                        (candidates is not None or search_fn is not None):
                    raw = _call_flexible(search_fn_mod, data, frame,
                                         candidates=candidates,
                                         search_fn=search_fn)
                    if isinstance(raw, dict) and raw:
                        return _normalize_frame_analysis(
                            raw, frame, "frame_search")
                else:
                    errors["frame_search"] = (
                        "presente ma non chiamato: nessuna analyze_frame "
                        "e nessun candidato/search_fn da passargli "
                        "(niente rete implicita)")
            except Exception as exc:
                errors["frame_search"] = f"{type(exc).__name__}: {exc}"
    result = _normalize_frame_analysis({}, frame, "none")
    result["available"] = False
    result["note"] = ("nessun analizzatore frame disponibile: solo "
                      "hash e timestamp")
    if errors:
        result["errors"] = errors
    return result


# ----------------------------------------------------------------------
# Aggregazione testo / oggetti / scena + confidenza onesta
# ----------------------------------------------------------------------
def _keywords(text: str, limit: int = 10) -> list[str]:
    words = re.findall(r"[A-Za-zÀ-ÿ0-9]{3,}", (text or "").lower())
    ranked = Counter(w for w in words if w not in _STOPWORDS)
    return [w for w, _ in ranked.most_common(limit)]


def aggregate_frames(frame_analyses, metadata: dict | None = None,
                     limits: VideoLimits = DEFAULT_LIMITS) -> dict:
    """Aggrega le analisi per frame: oggetti, testo, scena, timeline."""
    analyses = list(frame_analyses or [])
    objects: dict[str, dict] = {}
    texts, seen_text = [], set()
    scenes: dict[str, dict] = {}
    colors: dict[str, dict] = {}
    face_frames, face_max = [], 0
    for analysis in analyses:
        ts = analysis.get("timestamp_s")
        for obj in analysis.get("objects") or []:
            entry = objects.setdefault(obj["label"], {
                "label": obj["label"], "detections": 0, "frames_seen": 0,
                "timestamps_s": [], "confidences": []})
            entry["detections"] += 1
            if ts not in entry["timestamps_s"]:
                entry["timestamps_s"].append(ts)
                entry["frames_seen"] += 1
            if obj.get("confidence") is not None:
                entry["confidences"].append(obj["confidence"])
        text = (analysis.get("text") or "").strip()
        normalized = re.sub(r"\s+", " ", text.lower())
        if text and normalized not in seen_text:
            seen_text.add(normalized)
            texts.append({"timestamp_s": ts, "text": text})
        scene = analysis.get("scene") or {}
        tags = scene.get("tags") or (
            [{"tag": scene["label"], "confidence": None}]
            if scene.get("label") else [])
        for tag in tags:
            name = str(tag.get("tag") or "").strip()
            if not name:
                continue
            entry = scenes.setdefault(name, {
                "tag": name, "frames_seen": 0, "timestamps_s": [],
                "confidences": []})
            if ts not in entry["timestamps_s"]:
                entry["timestamps_s"].append(ts)
                entry["frames_seen"] += 1
            if tag.get("confidence") is not None:
                entry["confidences"].append(float(tag["confidence"]))
        for color in analysis.get("colors") or []:
            if not isinstance(color, dict) or not color.get("hex"):
                continue
            entry = colors.setdefault(color["hex"], {
                "hex": color["hex"], "name_it": color.get("name_it"),
                "name_en": color.get("name_en"), "fraction_sum": 0.0,
                "frames_seen": 0})
            entry["fraction_sum"] += float(color.get("fraction") or 0)
            entry["frames_seen"] += 1
        if analysis.get("face_count"):
            face_frames.append(ts)
            face_max = max(face_max, int(analysis["face_count"]))

    def _finish(entry):
        confidences = entry.pop("confidences", [])
        entry["confidence_max"] = max(confidences) if confidences else None
        entry["confidence_mean"] = round(
            sum(confidences) / len(confidences), 4) if confidences else None
        stamps = [t for t in entry.get("timestamps_s", [])
                  if t is not None]
        entry["first_seen_s"] = min(stamps) if stamps else None
        entry["last_seen_s"] = max(stamps) if stamps else None
        return entry

    object_list = sorted((_finish(e) for e in objects.values()),
                         key=lambda e: (-e["frames_seen"],
                                        -(e["confidence_max"] or 0)))
    scene_list = sorted((_finish(e) for e in scenes.values()),
                        key=lambda e: (-e["frames_seen"],
                                       -(e["confidence_max"] or 0)))
    total_frames = max(1, len(analyses))
    color_list = sorted(
        ({"hex": e["hex"], "name_it": e["name_it"],
          "name_en": e["name_en"],
          "mean_fraction": round(e["fraction_sum"] / total_frames, 4),
          "frames_seen": e["frames_seen"]} for e in colors.values()),
        key=lambda e: -e["mean_fraction"])[:8]
    combined_text = "\n".join(t["text"] for t in texts)[
        :limits.max_text_chars]

    # Timeline per scena: segmenti consecutivi con oggetti/testo propri.
    timeline = []
    for analysis in analyses:
        scene_id = analysis.get("scene_id", 0)
        if not timeline or timeline[-1]["scene_id"] != scene_id:
            timeline.append({"scene_id": scene_id,
                             "start_s": analysis.get("timestamp_s"),
                             "end_s": analysis.get("timestamp_s"),
                             "frames": 0, "objects": Counter(),
                             "texts": [], "scene_labels": Counter()})
        segment = timeline[-1]
        segment["end_s"] = analysis.get("timestamp_s")
        segment["frames"] += 1
        for obj in analysis.get("objects") or []:
            segment["objects"][obj["label"]] += 1
        if analysis.get("text"):
            segment["texts"].append(analysis["text"][:160])
        label = (analysis.get("scene") or {}).get("label")
        if label:
            segment["scene_labels"][label] += 1
    for segment in timeline:
        segment["objects"] = [label for label, _ in
                              segment["objects"].most_common()]
        segment["scene_label"] = segment["scene_labels"].most_common(1)[0][0] \
            if segment["scene_labels"] else None
        del segment["scene_labels"]

    return {
        "frames_analyzed": len(analyses),
        "frames_available": sum(1 for a in analyses if a.get("available")),
        "objects": object_list,
        "text_segments": texts,
        "combined_text": combined_text,
        "text_keywords": _keywords(combined_text),
        "scenes": scene_list,
        "scene_label": scene_list[0]["tag"] if scene_list else None,
        "colors": color_list,
        "faces": {"max_in_frame": face_max,
                  "frames_with_faces": len(face_frames),
                  "timestamps_s": face_frames,
                  "note": "solo presenza generica, nessuna "
                          "identificazione"},
        "timeline": timeline,
    }


def build_search_queries(aggregate: dict, max_queries: int = 6) -> list[dict]:
    """Query testuali da oggetti, testo OCR e scena aggregati."""
    queries, seen = [], set()

    def add(query, kind, reason):
        query = re.sub(r"\s+", " ", str(query)).strip().lower()
        if len(query) >= 3 and query not in seen:
            seen.add(query)
            queries.append({"query": query, "kind": kind, "reason": reason})

    labels = [o["label"] for o in aggregate.get("objects") or []]
    for label in labels[:4]:
        add(label, "object", "oggetto rilevato nei frame")
    if len(labels) > 1:
        add(" ".join(labels[:4]), "objects", "combinazione di oggetti")
    keywords = aggregate.get("text_keywords") or []
    if keywords:
        add(" ".join(keywords[:5]), "ocr", "parole chiave dal testo OCR")
    for scene in (aggregate.get("scenes") or [])[:2]:
        clean = re.sub(r"\(.*?\)", "", scene["tag"]).strip()
        if clean and "persone" not in clean:
            add(clean, "scene", "scena aggregata dai frame")
    colors = [c["name_en"] for c in (aggregate.get("colors") or [])[:1]
              if c.get("name_en") not in (None, "white", "black", "gray")]
    if colors and labels:
        add(f"{colors[0]} {labels[0]}", "color+object",
            "colore dominante + oggetto principale")
    return queries[:max(1, int(max_queries))]


def estimate_confidence(metadata: dict, extraction: dict,
                        aggregate: dict) -> dict:
    """Confidenza onesta e scomposta: mai alta senza pixel analizzati.

    Tetti espliciti: solo metadati <= 0.25; frame senza analisi pixel
    <= 0.45; meno di 3 frame analizzati <= 0.60; nessun oggetto/testo/
    scena <= 0.70. E' una stima euristica dichiarata, non una misura.
    """
    frames = extraction.get("frames") or []
    analyzed = aggregate.get("frames_analyzed", 0)
    available = aggregate.get("frames_available", 0)
    duration = metadata.get("duration_s")
    meta_parts = [bool(duration), bool(metadata.get("width")),
                  bool(metadata.get("video_codec")),
                  bool(metadata.get("tracks"))]
    metadata_score = sum(meta_parts) / len(meta_parts)
    span = 0.0
    stamps = [f["timestamp_s"] for f in frames
              if f.get("timestamp_s") is not None]
    if stamps and duration:
        span = min(1.0, (max(stamps) - min(stamps)) / duration) \
            if len(stamps) > 1 else 0.1
    coverage = min(1.0, analyzed / 8.0) * 0.6 + span * 0.4 \
        if analyzed else 0.0
    analysis_ratio = available / analyzed if analyzed else 0.0
    evidence_parts = [bool(aggregate.get("objects")),
                      bool(aggregate.get("combined_text")),
                      bool(aggregate.get("scenes"))]
    evidence = sum(evidence_parts) / len(evidence_parts)
    score = (metadata_score * 0.20 + coverage * 0.35
             + analysis_ratio * 0.25 + evidence * 0.20)
    caps, limitations = [], []
    if not frames:
        caps.append(0.25)
        limitations.append("nessun frame decodificato (fallback "
                           "metadati): contenuto visivo non osservato")
    elif not available:
        caps.append(0.45)
        limitations.append("frame estratti ma nessuna analisi pixel "
                           "riuscita (lens/frame_search assenti)")
    if 0 < available < 3:
        caps.append(0.60)
        limitations.append(f"solo {available} frame analizzati: "
                           "copertura temporale debole")
    if frames and not any(evidence_parts):
        caps.append(0.70)
        limitations.append("nessun oggetto/testo/scena rilevato nei frame")
    elif frames and not evidence_parts[0] and not evidence_parts[1]:
        caps.append(0.80)
        limitations.append("nessun oggetto ne' testo rilevato: solo "
                           "scena/colore euristici")
    if extraction.get("backend") == "ffmpeg":
        limitations.append("timestamp ffmpeg stimati dal filtro fps")
    if not duration:
        limitations.append("durata non dichiarata nei metadati MP4")
    if caps:
        score = min(score, min(caps))
    score = round(max(0.0, min(0.95, score)), 4)
    level = "alta" if score >= 0.7 else "media" if score >= 0.4 \
        else "bassa"
    return {"score": score, "level": level, "is_estimate": True,
            "components": {
                "metadata": round(metadata_score, 4),
                "frame_coverage": round(coverage, 4),
                "analysis_success": round(analysis_ratio, 4),
                "evidence": round(evidence, 4)},
            "caps_applied": caps, "limitations": limitations,
            "note": "stima euristica da copertura/analisi/evidenze, "
                    "non una probabilita' misurata"}


# ----------------------------------------------------------------------
# Reverse search: candidati iniettabili, ranking spiegabile, offline
# ----------------------------------------------------------------------
def _candidate_field(candidate, *names, default=None):
    for name in names:
        value = candidate.get(name) if isinstance(candidate, dict) \
            else getattr(candidate, name, None)
        if value not in (None, ""):
            return value
    return default


def _rank_candidate(analysis: dict, candidate, queries) -> dict:
    aggregate = analysis.get("aggregate") or {}
    title = str(_candidate_field(candidate, "title", "name",
                                 default="(senza titolo)"))
    url = str(_candidate_field(candidate, "url", "link", default=""))
    tags = _candidate_field(candidate, "tags", "keywords", default=[]) or []
    cand_objects = _candidate_field(candidate, "objects", default=[]) or []
    haystack = (title + " " + " ".join(str(t) for t in tags) + " "
                + " ".join(str(o.get("label", o)) if isinstance(o, dict)
                           else str(o) for o in cand_objects)).lower()
    query_words = set()
    for query in queries:
        query_words.update(_keywords(query["query"], limit=12))
    components, matched = {}, {}
    if query_words:
        hits = sorted(w for w in query_words if w in haystack)
        components["text"] = round(len(hits) / len(query_words), 4)
        matched["terms"] = hits
    labels = {o["label"] for o in aggregate.get("objects") or []}
    if labels:
        hits = sorted(label for label in labels if label in haystack)
        components["objects"] = round(len(hits) / len(labels), 4)
        matched["objects"] = hits
    cand_hash = _candidate_field(candidate, "phash", "dhash", default=None)
    if isinstance(cand_hash, dict):
        cand_hash = cand_hash.get("dhash")
    cand_bytes = _candidate_field(candidate, "data", "bytes",
                                  "thumbnail_bytes", default=None)
    if not cand_hash and isinstance(cand_bytes, (bytes, bytearray)):
        cand_hash = frame_hash(bytes(cand_bytes))["dhash"]
    hash_distance = None
    if cand_hash:
        distances = [d for frame in analysis.get("frames") or []
                     if frame.get("hash_kind", "dhash") == "dhash"
                     and (d := hamming_distance(frame.get("dhash"),
                                                str(cand_hash)))
                     is not None]
        if distances:
            hash_distance = min(distances)
            components["hash"] = round(1.0 - hash_distance / 64.0, 4)
    weights = {"hash": 0.45, "text": 0.30, "objects": 0.25}
    active = {k: weights[k] for k in components}
    score = (sum(components[k] * w for k, w in active.items())
             / sum(active.values())) if active else 0.0
    verdict = ("candidato forte, da verificare" if score >= 0.75 else
               "candidato plausibile" if score >= 0.45 else
               "candidato debole")
    clean = _strip_identity(candidate) if isinstance(candidate, dict) \
        else {}
    return {"title": title, "url": url,
            "source": str(_candidate_field(candidate, "source",
                                           default="")),
            "score": round(score, 4), "components": components,
            "matched": matched, "hash_distance": hash_distance,
            "near_duplicate_frame": bool(hash_distance is not None
                                         and hash_distance <= 6),
            "verdict": verdict,
            "extra": {k: v for k, v in clean.items()
                      if k not in ("title", "url", "link", "source",
                                   "tags", "keywords", "objects",
                                   "phash", "dhash", "data", "bytes",
                                   "thumbnail_bytes")}}


def reverse_search_candidates(analysis: dict, *, candidates=None,
                              search_fn=None, frame_search_fn=None,
                              limit: int = 20) -> dict:
    """Ranking di candidati reverse-search forniti/iniettati.

    Sorgenti: ``candidates`` del chiamante; ``search_fn(query)``
    iniettata; ``frame_search_fn(frame, query)`` iniettata sui frame
    rappresentativi (primo frame di ogni scena). Senza nessuna delle
    tre NON viene fatta rete: si restituiscono le query derivate e
    risultati vuoti dichiarati. I candidati sono ipotesi da verificare,
    mai una fonte confermata.
    """
    queries = analysis.get("search_queries") or build_search_queries(
        analysis.get("aggregate") or {})
    pool, errors = [], {}
    if candidates is not None:
        pool = list(candidates)
    elif search_fn is not None:
        for query in queries[:3]:
            try:
                pool.extend(search_fn(query["query"]) or [])
            except Exception as exc:
                errors[query["query"]] = f"{type(exc).__name__}: {exc}"
    elif frame_search_fn is not None:
        representatives, seen_scenes = [], set()
        for frame in analysis.get("frames") or []:
            if frame.get("scene_id") not in seen_scenes:
                seen_scenes.add(frame.get("scene_id"))
                representatives.append(frame)
        query_text = queries[0]["query"] if queries else ""
        for frame in representatives[:6]:
            try:
                found = _call_flexible(frame_search_fn, frame, query_text,
                                       query=query_text)
                if isinstance(found, dict):
                    found = found.get("results") or found.get("candidates") \
                        or []
                pool.extend(found or [])
            except Exception as exc:
                errors[f"frame@{frame.get('timestamp_s')}"] = \
                    f"{type(exc).__name__}: {exc}"
    ranked, seen = [], set()
    for candidate in pool:
        entry = _rank_candidate(analysis, candidate, queries)
        key = entry["url"].rstrip("/").lower() or entry["title"].lower()
        if key in seen:
            continue
        seen.add(key)
        ranked.append(entry)
    ranked.sort(key=lambda e: -e["score"])
    performed = candidates is not None or search_fn is not None \
        or frame_search_fn is not None
    return {"queries": queries, "results": ranked[:max(1, int(limit))],
            "errors": errors, "performed": performed,
            "privacy": PRIVACY_NOTICE,
            "note": ("ranking locale su hash frame + testo/oggetti; "
                     "candidati da verificare, nessuna fonte confermata"
                     if performed else
                     "nessuna reverse search eseguita: fornisci "
                     "candidates=, search_fn= o frame_search_fn= "
                     "(questo modulo non usa la rete)")}


search_candidates = reverse_search_candidates


# ----------------------------------------------------------------------
# Analisi completa
# ----------------------------------------------------------------------
def _format_duration(seconds) -> str:
    if seconds is None:
        return "durata sconosciuta"
    seconds = float(seconds)
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, rest = divmod(int(round(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return (f"{hours}h {minutes:02d}m {rest:02d}s" if hours
            else f"{minutes}m {rest:02d}s")


def summary_text(analysis: dict) -> str:
    """Descrizione italiana breve, solo da dati presenti nell'analisi."""
    meta = analysis.get("metadata") or {}
    aggregate = analysis.get("aggregate") or {}
    parts = [f"Video MP4 {_format_duration(meta.get('duration_s'))}"]
    if meta.get("width") and meta.get("height"):
        parts[0] += f", {meta['width']}x{meta['height']}"
    if meta.get("video_codec"):
        parts[0] += f", codec {meta['video_codec']}"
    parts[0] += "."
    extraction = analysis.get("extraction") or {}
    if extraction.get("backend") == "metadata":
        parts.append("Nessun frame decodificato (fallback metadati "
                     "stdlib): il contenuto visivo non e' stato osservato.")
    else:
        parts.append(
            f"Analizzati {aggregate.get('frames_analyzed', 0)} frame "
            f"adattivi in {extraction.get('scene_count', 0)} scena/e "
            f"(backend {extraction.get('backend')}).")
    if aggregate.get("scene_label"):
        parts.append(f"Scena prevalente: {aggregate['scene_label']}.")
    objects = aggregate.get("objects") or []
    if objects:
        parts.append("Oggetti rilevati: " + ", ".join(
            f"{o['label']} (in {o['frames_seen']} frame)"
            for o in objects[:6]) + ".")
    if aggregate.get("combined_text"):
        parts.append("Testo letto nei frame: "
                     f"\"{aggregate['combined_text'][:160]}\".")
    faces = aggregate.get("faces") or {}
    if faces.get("max_in_frame"):
        parts.append(f"Volti presenti: fino a {faces['max_in_frame']} "
                     "in un frame (solo presenza, nessuna "
                     "identificazione).")
    confidence = analysis.get("confidence") or {}
    if confidence:
        parts.append(f"Confidenza {confidence.get('level')} "
                     f"({confidence.get('score'):.0%}, stima euristica).")
    return " ".join(parts)


def analyze_video(source, *, filename: str | None = None,
                  max_frames: int = 24, sample_fps: float | None = None,
                  scene_threshold: int = 12, backend: str = "auto",
                  frame_extractor=None, lens_analyzer=None,
                  frame_search_fn=None, use_lens: bool = True,
                  use_frame_search: bool = True, ocr: bool = False,
                  detector=None, face_detector=None,
                  candidates=None, search_fn=None,
                  local_model=None, env: dict | None = None,
                  timeout_s: float = 120.0,
                  include_frame_bytes: bool = False,
                  limits: VideoLimits = DEFAULT_LIMITS) -> dict:
    """Analisi completa di un MP4 caricato (bytes o percorso).

    Estrae frame adattivi (OpenCV lazy / ffmpeg / metadati stdlib),
    analizza ogni frame via lens/frame_search se presenti, aggrega
    testo/oggetti/scena, stima una confidenza onesta e, solo se il
    chiamante fornisce ``candidates``/``search_fn``/``frame_search_fn``,
    classifica i candidati di reverse search. Il modello locale
    open-weight resta solo un nome in configurazione (env
    ``VTOOL_VIDEO_MODEL``): mai scaricato ne' caricato da qui.
    """
    extraction = extract_frames(
        source, max_frames=max_frames, sample_fps=sample_fps,
        scene_threshold=scene_threshold, backend=backend,
        frame_extractor=frame_extractor, timeout_s=timeout_s,
        limits=limits, include_bytes=True)
    meta = extraction["metadata"]
    frame_analyses = [
        analyze_frame(frame, lens_analyzer=lens_analyzer,
                      frame_search_fn=frame_search_fn,
                      use_lens=use_lens, use_frame_search=use_frame_search,
                      ocr=ocr, detector=detector,
                      face_detector=face_detector,
                      candidates=candidates, search_fn=search_fn)
        for frame in extraction["frames"]]
    aggregate = aggregate_frames(frame_analyses, meta, limits=limits)
    frames_out = []
    for frame in extraction["frames"]:
        entry = {k: v for k, v in frame.items() if k != "data"}
        if include_frame_bytes:
            entry["data"] = frame.get("data")
        frames_out.append(entry)
    analysis = {
        "format": "mp4", "filename": filename
        or extraction["upload"].get("filename"),
        "bytes": extraction["upload"]["bytes"],
        "sha256": extraction["upload"]["sha256"],
        "metadata": meta,
        "extraction": {k: extraction[k] for k in (
            "backend", "candidate_frames", "scene_count", "warnings",
            "note") if k in extraction} | {
            k: extraction[k] for k in ("scanned_frames", "fps",
                                       "frame_count", "fps_filter")
            if extraction.get(k) is not None},
        "frames": frames_out,
        "frame_analyses": frame_analyses,
        "aggregate": aggregate,
        "local_model": LocalModelConfig.coerce(local_model, env=env)
        .to_dict(),
        "privacy": PRIVACY_NOTICE,
    }
    analysis["confidence"] = estimate_confidence(meta, extraction,
                                                 aggregate)
    analysis["search_queries"] = build_search_queries(aggregate)
    analysis["summary"] = summary_text(analysis)
    if candidates is not None or search_fn is not None \
            or frame_search_fn is not None:
        analysis["reverse_search"] = reverse_search_candidates(
            analysis, candidates=candidates, search_fn=search_fn,
            frame_search_fn=frame_search_fn)
    else:
        analysis["reverse_search"] = reverse_search_candidates(analysis)
    return analysis


analyze_upload = analyze_video


# ----------------------------------------------------------------------
# Chatbot sul video (deterministico, solo dati dell'analisi)
# ----------------------------------------------------------------------
def chat_about_video(analysis: dict, question: str,
                     history: list | None = None) -> dict:
    """Risponde a una domanda sul video usando solo l'analisi.

    Intent IT/EN: descrizione, durata/dimensioni/codec, oggetti (anche
    "quando compare X?"), testo OCR, scena, timeline/scene, colori,
    persone/volti (mai identificazione), confidenza/limiti, reverse
    search/candidati, modello locale configurato, privacy. Se un dato
    non c'e' lo dice: non inventa contenuto non osservato.
    """
    q = re.sub(r"\s+", " ", (question or "").lower()).strip()
    suggestions = ["Descrivi il video", "Che oggetti ci sono?",
                   "Che testo si legge?", "Quante scene ci sono?",
                   "Cerca candidati simili"]
    meta = analysis.get("metadata") or {}
    aggregate = analysis.get("aggregate") or {}
    extraction = analysis.get("extraction") or {}
    confidence = analysis.get("confidence") or {}

    def reply(answer, intent, evidence=None):
        return {"answer": answer, "intent": intent,
                "evidence": evidence or {}, "suggestions": suggestions}

    if not q:
        return reply("Fammi una domanda sul video: "
                     + "; ".join(suggestions) + ".", "help")
    if re.search(r"chi (è|e')|identifica|nome della persona|who is|"
                 r"recognize|riconosci|come si chiama", q):
        faces = aggregate.get("faces") or {}
        return reply(
            "Non identifico le persone: per privacy non faccio "
            "riconoscimento facciale. Posso solo dirti la presenza: "
            f"fino a {faces.get('max_in_frame', 0)} volti in un frame, "
            f"in {faces.get('frames_with_faces', 0)} frame analizzati.",
            "privacy_identity", {"faces": faces})
    if re.search(r"privacy|sicurezz|dati personali|gps|geolocal", q):
        return reply(PRIVACY_NOTICE + " L'analisi e' locale e la "
                     "reverse search usa solo candidati forniti o "
                     "funzioni iniettate dal chiamante.", "privacy")
    if re.search(r"modello|model|qwen|gemma|abliterat|llm|ai locale", q):
        model = analysis.get("local_model") or {}
        if model.get("configured"):
            return reply(
                f"Modello locale configurato: {model['name']} "
                f"(famiglia {model['family']}"
                + (f", variante {model['variant']}"
                   if model.get("variant") else "")
                + f", backend {model['backend']}). E' solo un nome in "
                "configurazione: non viene scaricato ne' caricato "
                "automaticamente.", "local_model", {"local_model": model})
        return reply("Nessun modello locale configurato: imposta "
                     "VTOOL_VIDEO_MODEL con il nome open-weight scelto "
                     "(Qwen, Gemma, una variante abliterated...). "
                     "Resta solo configurazione, nessun download.",
                     "local_model", {"local_model": model})
    if re.search(r"confidenz|affidabil|sicuro|limiti|confidence|"
                 r"quanto (è|e') (certo|affidabile)", q):
        limits_text = "; ".join(confidence.get("limitations") or []) \
            or "nessun limite particolare rilevato"
        return reply(
            f"Confidenza {confidence.get('level', '?')} "
            f"({confidence.get('score', 0):.0%}, stima euristica da "
            f"copertura frame/analisi/evidenze). Limiti: {limits_text}.",
            "confidence", {"confidence": confidence})
    # "Quando compare X?" prima dell'intent oggetti generico.
    if re.search(r"quando|a che (secondo|minuto)|when|timestamp", q):
        for obj in aggregate.get("objects") or []:
            if obj["label"] in q:
                stamps = ", ".join(
                    _format_duration(t) for t in obj["timestamps_s"]
                    if t is not None)
                return reply(
                    f"'{obj['label']}' compare in {obj['frames_seen']} "
                    f"frame analizzati, ai timestamp: {stamps} "
                    f"(primo {_format_duration(obj['first_seen_s'])}, "
                    f"ultimo {_format_duration(obj['last_seen_s'])}).",
                    "when_object", {"object": obj})
        for segment in aggregate.get("text_segments") or []:
            words = _keywords(segment["text"], limit=6)
            if any(word in q for word in words):
                return reply(
                    f"Il testo \"{segment['text'][:120]}\" si legge a "
                    f"{_format_duration(segment['timestamp_s'])}.",
                    "when_text", {"segment": segment})
        return reply("Non ho timestamp per questo elemento: gli oggetti "
                     "rilevati sono "
                     + (", ".join(o["label"] for o in
                                  aggregate.get("objects") or [])
                        or "nessuno") + ".", "when_object")
    if re.search(r"testo|scritto|leggi|ocr|text|read|sottotitol", q):
        if aggregate.get("combined_text"):
            lines = "; ".join(
                f"[{_format_duration(s['timestamp_s'])}] {s['text'][:120]}"
                for s in aggregate["text_segments"])
            return reply(f"Testo letto nei frame: {lines}", "ocr",
                         {"text_segments": aggregate["text_segments"]})
        if extraction.get("backend") == "metadata":
            return reply("Nessun frame decodificato (fallback metadati): "
                         "il testo nel video non e' stato osservato.",
                         "ocr")
        return reply("Nessun testo rilevato nei frame analizzati "
                     "(OCR eseguito solo se richiesto con ocr=True e "
                     "motore disponibile).", "ocr")
    if re.search(r"quante persone|quanti volti|persone|volti|face|people",
                 q):
        faces = aggregate.get("faces") or {}
        people = next((o for o in aggregate.get("objects") or []
                       if o["label"] == "person"), None)
        extra = (f" Il detector segnala la classe generica 'person' in "
                 f"{people['frames_seen']} frame." if people else "")
        return reply(
            f"Presenza volti: fino a {faces.get('max_in_frame', 0)} in "
            f"un frame, in {faces.get('frames_with_faces', 0)} frame "
            f"analizzati (solo presenza, nessuna identificazione)."
            f"{extra}", "faces", {"faces": faces})
    if re.search(r"oggett|cosa si vede|object|what is in|che cosa c'è", q):
        objects = aggregate.get("objects") or []
        if not objects:
            return reply(
                "Nessun oggetto rilevato"
                + (" (nessun frame decodificato: fallback metadati)."
                   if extraction.get("backend") == "metadata" else
                   " nei frame analizzati."), "objects")
        lines = []
        for obj in objects:
            conf = (f", confidenza max {obj['confidence_max']:.0%}"
                    if obj.get("confidence_max") is not None else "")
            lines.append(f"{obj['label']} in {obj['frames_seen']} frame "
                         f"(da {_format_duration(obj['first_seen_s'])} a "
                         f"{_format_duration(obj['last_seen_s'])}{conf})")
        return reply("Oggetti rilevati: " + "; ".join(lines) + ".",
                     "objects", {"objects": objects})
    if re.search(r"scene|quante scene|cambi scena|timeline|sequenza|"
                 r"struttura", q):
        timeline = aggregate.get("timeline") or []
        if not timeline:
            return reply("Nessuna scena osservata: "
                         + ("fallback metadati, zero frame."
                            if extraction.get("backend") == "metadata"
                            else "nessun frame analizzato."), "timeline")
        lines = []
        for segment in timeline:
            detail = segment.get("scene_label") or "scena generica"
            if segment.get("objects"):
                detail += " (" + ", ".join(segment["objects"][:3]) + ")"
            lines.append(f"scena {segment['scene_id'] + 1} "
                         f"[{_format_duration(segment['start_s'])}-"
                         f"{_format_duration(segment['end_s'])}]: {detail}")
        return reply(f"{len(timeline)} scena/e dai cambi dHash: "
                     + "; ".join(lines) + ".", "timeline",
                     {"timeline": timeline})
    if re.search(r"scena|ambiente|interno|esterno|paesaggio|scene", q):
        scenes = aggregate.get("scenes") or []
        if not scenes:
            return reply("Scena non determinabile dai frame analizzati "
                         "(euristica locale senza evidenze sufficienti).",
                         "scene")
        lines = "; ".join(
            f"{s['tag']} in {s['frames_seen']} frame"
            + (f" (confidenza max {s['confidence_max']:.0%})"
               if s.get("confidence_max") is not None else "")
            for s in scenes[:4])
        return reply(f"Scena prevalente: {aggregate.get('scene_label')}. "
                     f"Indizi aggregati: {lines}. E' un'euristica "
                     "locale, non una certezza.", "scene",
                     {"scenes": scenes})
    if re.search(r"colore|colori|color|palette", q):
        colors = aggregate.get("colors") or []
        if not colors:
            return reply("Colori non analizzabili (nessun frame o "
                         "analisi pixel assente).", "colors")
        return reply("Colori prevalenti nei frame: " + ", ".join(
            f"{c['name_it'] or c['hex']} {c['hex']} "
            f"({c['mean_fraction']:.0%} medio)" for c in colors[:5])
            + ".", "colors", {"colors": colors})
    if re.search(r"durata|dimension|formato|risoluzion|codec|fps|"
                 r"quanto dura|grande|peso|size|format", q):
        tracks = ", ".join(
            f"{t['type']}/{t.get('codec') or '?'}"
            for t in meta.get("tracks") or []) or "nessuna traccia letta"
        return reply(
            f"MP4 {_format_duration(meta.get('duration_s'))}, "
            f"{meta.get('width')}x{meta.get('height')} px, codec video "
            f"{meta.get('video_codec') or 'sconosciuto'}"
            + (f", ~{meta['fps_estimate']} fps stimati"
               if meta.get("fps_estimate") else "")
            + f", {analysis.get('bytes')} byte. Tracce: {tracks}.",
            "dimensions", {"metadata": meta})
    if re.search(r"cerca|simili|search|similar|candidat|fonte|origine|"
                 r"reverse|da dove viene", q):
        reverse = analysis.get("reverse_search") or {}
        results = reverse.get("results") or []
        if results:
            lines = "; ".join(
                f"{r['title']} ({r['score']:.0%}, {r['verdict']})"
                + (f" {r['url']}" if r["url"] else "")
                for r in results[:5])
            return reply("Candidati reverse search (da verificare, "
                         f"nessuna fonte confermata): {lines}.",
                         "reverse_search", {"results": results})
        queries = analysis.get("search_queries") or []
        return reply(
            "Nessuna reverse search eseguita (questo modulo non usa la "
            "rete): fornisci candidati o una search_fn. Query derivate "
            "dal video: "
            + ("; ".join(f"\"{x['query']}\"" for x in queries)
               or "nessuna, evidenze insufficienti") + ".",
            "reverse_search", {"queries": queries})
    if re.search(r"frame|fotogramm|campion|backend|estrazion", q):
        return reply(
            f"Backend estrazione: {extraction.get('backend')}; "
            f"{aggregate.get('frames_analyzed', 0)} frame analizzati su "
            f"{extraction.get('candidate_frames', 0)} candidati, "
            f"{extraction.get('scene_count', 0)} scena/e (selezione "
            "adattiva su dHash + copertura temporale).", "frames",
            {"extraction": extraction})
    if re.search(r"descrivi|descrizione|riassumi|describe|summary|"
                 r"che video|di cosa parla", q):
        return reply(analysis.get("summary") or summary_text(analysis),
                     "describe")
    return reply("Non ho un dato certo per rispondere a questo. "
                 + (analysis.get("summary") or summary_text(analysis))
                 + " Prova a chiedermi: " + "; ".join(suggestions) + ".",
                 "fallback")


class VideoSession:
    """Sessione su un video: analisi una volta, poi chat/ricerca."""

    def __init__(self, source, **analyze_kwargs):
        self.analysis = analyze_video(source, **analyze_kwargs)
        self.history: list[dict] = []

    def ask(self, question: str) -> dict:
        result = chat_about_video(self.analysis, question, self.history)
        self.history.append({"question": question, **result})
        return result

    def search(self, candidates=None, search_fn=None,
               frame_search_fn=None, limit: int = 20) -> dict:
        return reverse_search_candidates(
            self.analysis, candidates=candidates, search_fn=search_fn,
            frame_search_fn=frame_search_fn, limit=limit)


__all__ = [
    "DEFAULT_LIMITS", "PRIVACY_NOTICE", "LocalModelConfig", "ModelConfig",
    "VideoError", "VideoLimits", "VideoSession", "aggregate_frames",
    "analyze_frame", "analyze_upload", "analyze_video", "available",
    "build_search_queries", "chat_about_video",
    "detect_scene_changes", "dhash_from_gray", "estimate_confidence",
    "extract_frames", "frame_hash", "hamming_distance",
    "load_local_model", "mp4_metadata", "parse_mp4_boxes",
    "parse_mp4_metadata", "reverse_search_candidates",
    "search_candidates", "select_adaptive_frames", "sniff_mp4",
    "summary_text", "validate_upload", "validate_video_upload",
]
