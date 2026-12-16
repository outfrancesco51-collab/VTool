"""Ricerca del video sorgente da un frame caricato (bytes o percorso).

Pipeline
--------
1. **Upload validato** — byte o path, limiti espliciti di dimensione;
   formato/dimensioni dai magic bytes, mai dall'estensione dichiarata.
2. **Estrazione evidenze** — usa ``vtool.lens`` se presente (colori,
   scena euristica, hash percettivo dHash/aHash, OCR opzionale,
   oggetti da detector iniettabile, presenza volti). Se ``lens`` non
   c'e', fallback stdlib dichiarato (solo header + SHA-256 + gli
   eventuali motori iniettati). YOLO NON parte mai di default: il suo
   loader scaricherebbe pesi, quindi serve ``use_yolo=True`` esplicito.
3. **Modello vision open opzionale e lazy** — configurabile con la
   variabile d'ambiente ``VTOOL_VISION_MODEL`` (id Hugging Face o path
   locale di un modello image-text-to-text, es. un Qwen2-VL o uno
   SmolVLM gia' scaricato dall'utente). Viene importato/caricato solo
   alla prima analisi che lo richiede, mai all'import del modulo, e
   con ``local_files_only=True``: **nessun download automatico**. Il
   download avviene solo se l'utente lo abilita esplicitamente con
   ``VTOOL_VISION_ALLOW_DOWNLOAD=1`` o ``allow_download=True``.
   ``trust_remote_code`` resta sempre ``False``. Se il modello non e'
   configurato, assente in locale o fallisce, l'analisi continua con
   le sole evidenze Lens e lo dichiara (mai risultati simulati).
   In alternativa si inietta ``vision_model=`` (callable/oggetto) o
   ``vision_loader=`` per i test offline.
4. **Query costruite dalle evidenze** — frasi/parole del testo OCR e
   del testo letto dal modello vision, keyword/caption vision,
   combinazioni di oggetti, scena+oggetto, colore+oggetto. Ogni query
   porta tipo, motivo e peso; le generiche (solo colore/scena) pesano
   poco e da sole non bastano a dichiarare un video "probabile".
5. **Ricerca video** — di default ``vtool.providers.search_all``
   (fallback ``vtool.core.search``), oppure ``search_fn`` iniettabile
   per i test: ``search_fn(query)``, ``search_fn(query, limit)`` o
   ``search_fn(query, limit, sites)``, che restituisce una lista di
   dict/oggetti stile ``VideoResult`` oppure una tupla
   ``(risultati, errori)`` come ``providers.search_all``.
6. **Ranking con confidenza onesta e calibrata** — componenti di
   evidenza separate e spiegate (testo OCR, testo/keyword vision,
   oggetti, scena/colori, match con le query e loro rango, hash
   percettivo della thumbnail se confrontabile). La confidenza e'
   compressa dalla copertura delle evidenze disponibili e cappata a
   :data:`MAX_CONFIDENCE` (0.97): **mai 100%**, nemmeno con hash
   identico e titolo perfetto, perche' un frame puo' venire da una
   copia, una reaction o un re-upload. Se il migliore e' sotto soglia
   o troppo vicino al secondo, il modulo lo dice invece di fingere.

PRIVACY — NESSUNA IDENTIFICAZIONE DI PERSONE
--------------------------------------------
Niente riconoscimento facciale, embedding o nomi di persone: i volti
sono solo contati come presenza generica, i campi di identita'
restituiti da detector/modello vision vengono rimossi, il prompt del
modello vision vieta esplicitamente di identificare chi appare e
l'autore probabile deriva **solo** dai metadati dei video candidati
(canale/uploader dichiarati dalla piattaforma), mai dal volto o da
una supposizione del modello sul frame.
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.util
import inspect
import io
import json
import math
import os
import re
import struct
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "MAX_CONFIDENCE", "PRIVACY_NOTICE", "VISION_PROMPT",
    "FrameSearchError", "VisionConfig", "available",
    "vision_model_status", "extract_frame_features", "analyze_frame",
    "build_frame_queries", "rank_candidates", "search_frame",
    "find_video_from_frame", "search_from_frame", "clear_vision_cache",
]

PRIVACY_NOTICE = (
    "Nessuna identificazione di persone: i volti sono solo contati "
    "come presenza generica, nessun riconoscimento facciale. "
    "L'autore probabile deriva solo dai metadati dei video candidati.")

# Tetto assoluto della confidenza: mai 100%, per costruzione.
MAX_CONFIDENCE = 0.97
# Sotto questa confidenza il miglior candidato NON viene dichiarato
# "video probabile": restano solo candidati deboli da verificare.
PROBABLE_THRESHOLD = 0.35

VISION_PROMPT = (
    "Descrivi questo frame di un video per ritrovarne la sorgente. "
    "Rispondi SOLO con un oggetto JSON con le chiavi: \"caption\" "
    "(descrizione breve della scena), \"text\" (testo visibile nel "
    "frame, trascritto alla lettera, o stringa vuota), \"objects\" "
    "(lista di oggetti generici visibili), \"scene\" (tipo di scena), "
    "\"keywords\" (parole chiave utili per cercare il video). "
    "NON identificare le persone: niente nomi, niente identita', "
    "niente autore/canale supposto; al massimo 'una persona' generica.")

_IDENTITY_KEYS = frozenset({
    "name", "identity", "person_id", "person_name", "face_id",
    "embedding", "embeddings", "template", "biometric", "age",
    "gender", "ethnicity", "race", "emotion", "author", "creator",
    "channel", "uploader", "celebrity", "recognized_person"})
_STOPWORDS = frozenset("""
il lo la i gli le un uno una di a da in con su per tra fra e o ma che
del della dei delle nel nella sul sulla al alla ai alle è sono come
the a an of to in on and or is are with for at by from this that it
video frame image immagine scena scene
""".split())
# Pesi delle componenti di evidenza (somma 1.0): l'hash della
# thumbnail e' l'evidenza piu' forte, colore/scena le piu' deboli.
_EVIDENCE_WEIGHTS = {
    "hash": 0.30, "ocr_text": 0.22, "vision_text": 0.14,
    "objects": 0.12, "query_match": 0.12, "scene_colors": 0.10,
}


class FrameSearchError(ValueError):
    """Errore di upload/validazione con codice macchina ``code``."""

    def __init__(self, message: str, code: str = "invalid_frame"):
        super().__init__(message)
        self.code = code


# ----------------------------------------------------------------------
# Configurazione modello vision (env, lazy, nessun download automatico)
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class VisionConfig:
    """Modello vision open opzionale.

    ``model_id`` vuoto = nessun modello (default). ``allow_download``
    e' ``False`` di default e va abilitato esplicitamente: senza, il
    loader passa ``local_files_only=True`` e un modello non gia'
    presente in locale produce un errore dichiarato, non un download.
    """

    model_id: str = ""
    device: str = "auto"            # auto | cpu | cuda
    max_new_tokens: int = 256
    allow_download: bool = False
    server_url: str = ""  # es. http://127.0.0.1:8080/v1 (llama.cpp/Ollama)

    @property
    def configured(self) -> bool:
        return bool(self.model_id.strip() or self.server_url.strip())

    @property
    def local_files_only(self) -> bool:
        return not self.allow_download

    @classmethod
    def from_env(cls, env: dict | None = None) -> "VisionConfig":
        env = os.environ if env is None else env
        device = str(env.get("VTOOL_VISION_DEVICE", "auto")).strip().lower()
        try:
            tokens = int(env.get("VTOOL_VISION_MAX_TOKENS", 256))
        except (TypeError, ValueError):
            tokens = 256
        return cls(
            model_id=str(env.get("VTOOL_VISION_MODEL", "")).strip(),
            device=device if device in ("auto", "cpu", "cuda") else "auto",
            max_new_tokens=max(16, min(1024, tokens)),
            server_url=str(env.get("VTOOL_VISION_SERVER", "")).strip().rstrip("/"),
            allow_download=str(
                env.get("VTOOL_VISION_ALLOW_DOWNLOAD", "")).strip().lower()
            in ("1", "true", "yes", "si", "sì", "on"))

    def to_dict(self) -> dict:
        return {"model_id": self.model_id, "configured": self.configured,
                "device": self.device,
                "max_new_tokens": self.max_new_tokens,
                "allow_download": self.allow_download,
                "server_url": self.server_url,
                "local_files_only": self.local_files_only}


def _package_present(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def vision_model_status(env: dict | None = None,
                        config: VisionConfig | None = None) -> dict:
    """Stato del modello vision senza importarlo ne' caricarlo."""
    cfg = config or VisionConfig.from_env(env)
    status = cfg.to_dict()
    status.update({
        "transformers_available": _package_present("transformers"),
        "pillow_available": _package_present("PIL"),
        "loaded": bool(_VISION_CACHE),
        "note": ("modello non configurato: imposta VTOOL_VISION_MODEL "
                 "con un modello vision open gia' scaricato in locale"
                 if not cfg.configured else
                 "caricamento lazy alla prima analisi, "
                 + ("download esplicitamente abilitato dall'utente"
                    if cfg.allow_download else
                    "local_files_only=True: nessun download automatico")),
    })
    return status


def available(env: dict | None = None) -> dict:
    """Stato dipendenze opzionali, senza importare quelle pesanti."""
    return {
        "lens": _load_lens() is not None,
        "pillow": _package_present("PIL"),
        "providers": _package_present("vtool.providers"),
        "core": _package_present("vtool.core"),
        "vision_model": vision_model_status(env),
        "privacy": PRIVACY_NOTICE,
    }


# ----------------------------------------------------------------------
# Lettura/validazione upload e fallback stdlib senza lens
# ----------------------------------------------------------------------
def _read_source(source, max_bytes: int) -> tuple[bytes, str | None]:
    if isinstance(source, (bytes, bytearray, memoryview)):
        data = bytes(source)
        if len(data) > max_bytes:
            raise FrameSearchError(
                f"frame troppo grande: {len(data)} byte > {max_bytes}",
                code="too_large")
        return data, None
    path = Path(source).expanduser()
    if not path.is_file():
        raise FrameSearchError(f"file non trovato: {path}",
                               code="not_found")
    if path.stat().st_size > max_bytes:
        raise FrameSearchError(
            f"frame troppo grande: {path.stat().st_size} byte > "
            f"{max_bytes}", code="too_large")
    return path.read_bytes(), path.name


def _load_lens():
    """``vtool.lens`` se presente, altrimenti None (fallback stdlib)."""
    for name in (f"{__package__}.lens" if __package__ else "lens",
                 "vtool.lens"):
        try:
            return importlib.import_module(name)
        except Exception:
            continue
    return None


def _sniff_format(data: bytes) -> str:
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if data[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "gif"
    if data[:2] == b"BM":
        return "bmp"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    return "unknown"


def _header_dimensions(data: bytes, fmt: str):
    try:
        if fmt == "png" and len(data) >= 24:
            return struct.unpack(">II", data[16:24])
        if fmt == "gif" and len(data) >= 10:
            return struct.unpack("<HH", data[6:10])
        if fmt == "bmp" and len(data) >= 26:
            w, h = struct.unpack("<ii", data[18:26])
            return abs(w), abs(h)
        if fmt == "webp" and len(data) >= 30 and data[12:16] == b"VP8X":
            return (int.from_bytes(data[24:27], "little") + 1,
                    int.from_bytes(data[27:30], "little") + 1)
        if fmt == "jpeg":
            i = 2
            while i + 9 < len(data):
                if data[i] != 0xFF:
                    i += 1
                    continue
                marker = data[i + 1]
                if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
                              0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                    h, w = struct.unpack(">HH", data[i + 5:i + 9])
                    return w, h
                if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
                    i += 2
                    continue
                i += 2 + struct.unpack(">H", data[i + 2:i + 4])[0]
    except (struct.error, IndexError):
        pass
    return None, None


def _fallback_analysis(data: bytes, filename: str | None) -> dict:
    """Analisi stdlib senza lens: header + hash file, resto dichiarato."""
    fmt = _sniff_format(data)
    if fmt == "unknown":
        raise FrameSearchError(
            "formato non supportato (attesi PNG/JPEG/GIF/BMP/WebP)",
            code="unsupported_format")
    width, height = _header_dimensions(data, fmt)
    if not width or not height:
        raise FrameSearchError("dimensioni non leggibili dall'header",
                               code="unreadable_dimensions")
    return {
        "format": fmt, "width": width, "height": height,
        "bytes": len(data), "available": False, "colors": [],
        "objects": [], "faces": [], "face_count": 0, "phash": None,
        "sha256": hashlib.sha256(data).hexdigest(),
        "ocr": {"requested": False, "available": False, "text": ""},
        "scene": {"label": "sconosciuta (lens assente)", "tags": []},
        "note": "vtool.lens assente: fallback stdlib, solo header",
    }


# ----------------------------------------------------------------------
# Sanitizzazione privacy e normalizzazione evidenze
# ----------------------------------------------------------------------
def _strip_identity(value):
    """Rimuove ricorsivamente campi di identita'/autore supposto."""
    if isinstance(value, dict):
        return {k: _strip_identity(v) for k, v in value.items()
                if str(k).strip().lower() not in _IDENTITY_KEYS}
    if isinstance(value, (list, tuple)):
        return [_strip_identity(v) for v in value]
    return value


def _clean_label(value) -> str:
    label = re.sub(r"\s+", " ", str(value or "")).strip().lower()
    return label[:60]


def _normalize_objects(raw, source: str) -> list[dict]:
    out = []
    for item in raw or []:
        if isinstance(item, str):
            item = {"label": item}
        if not isinstance(item, dict):
            continue
        item = _strip_identity(item)
        label = _clean_label(item.get("label") or item.get("class")
                             or item.get("category") or item.get("object"))
        if not label or label == "face":
            continue
        try:
            confidence = float(item.get("confidence",
                                        item.get("score")))
            confidence = round(max(0.0, min(1.0, confidence)), 4)
        except (TypeError, ValueError):
            confidence = None
        out.append({"label": label, "confidence": confidence,
                    "box": item.get("box"), "source": source})
    return out


def _merge_objects(*groups) -> list[dict]:
    merged: dict[str, dict] = {}
    for group in groups:
        for obj in group or []:
            current = merged.get(obj["label"])
            if current is None:
                merged[obj["label"]] = dict(obj, sources=[obj["source"]])
            else:
                if obj["source"] not in current["sources"]:
                    current["sources"].append(obj["source"])
                confs = [c for c in (current.get("confidence"),
                                     obj.get("confidence"))
                         if c is not None]
                current["confidence"] = max(confs) if confs else None
                current["box"] = current.get("box") or obj.get("box")
    return sorted(merged.values(),
                  key=lambda o: -(o.get("confidence") or 0.0))[:32]


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-zà-ÿ0-9]+", str(text or "").lower())


def _keywords(text: str, limit: int = 10) -> list[str]:
    ranked = Counter(t for t in _tokens(text)
                     if len(t) >= 3 and t not in _STOPWORDS)
    return [w for w, _ in ranked.most_common(limit)]


# ----------------------------------------------------------------------
# Modello vision: loader lazy locale + protocollo iniettabile
# ----------------------------------------------------------------------
_VISION_CACHE: dict = {}


def clear_vision_cache() -> None:
    _VISION_CACHE.clear()


def _server_vision_backend(config: VisionConfig):
    """Backend OpenAI-compat locale (llama.cpp/Ollama, GGUF abliterated)."""
    import base64, urllib.request
    def backend(data: bytes, prompt: str) -> str:
        fmt=_sniff_format(data); mime="image/png" if fmt=="png" else "image/jpeg"
        payload={"model":config.model_id or "local-vision","temperature":0,
         "max_tokens":config.max_new_tokens,
         "messages":[{"role":"user","content":[
           {"type":"text","text":prompt},
           {"type":"image_url","image_url":{"url":f"data:{mime};base64,"+base64.b64encode(data).decode()}}]}]}
        req=urllib.request.Request(config.server_url+"/chat/completions",
          data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"})
        with urllib.request.urlopen(req,timeout=120) as r:
            out=json.loads(r.read().decode())
        return out["choices"][0]["message"]["content"]
    return backend

def _default_vision_loader(config: VisionConfig):
    if config.server_url:
        return _server_vision_backend(config)
    """Carica un modello vision open con transformers, solo locale.

    Unico punto con import pesanti. ``local_files_only`` segue la
    config (True di default: nessun download automatico) e
    ``trust_remote_code`` e' sempre False.
    """
    from PIL import Image
    from transformers import AutoProcessor

    kwargs = {"local_files_only": config.local_files_only,
              "trust_remote_code": False}
    processor = AutoProcessor.from_pretrained(config.model_id, **kwargs)
    model, errors = None, []
    import transformers
    for class_name in ("AutoModelForImageTextToText",
                       "AutoModelForVision2Seq",
                       "AutoModelForCausalLM"):
        model_cls = getattr(transformers, class_name, None)
        if model_cls is None:
            continue
        try:
            model = model_cls.from_pretrained(config.model_id, **kwargs)
            break
        except Exception as exc:  # architettura diversa: prova la prossima
            errors.append(f"{class_name}: {type(exc).__name__}: {exc}")
    if model is None:
        raise RuntimeError(
            "nessuna classe transformers ha caricato il modello "
            f"{config.model_id!r} in locale: " + "; ".join(errors))
    device = config.device
    if device == "auto":
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"
    try:
        model = model.to(device)
    except Exception:
        device = "cpu"
    model.eval()

    def backend(data: bytes, prompt: str) -> str:
        import torch
        with Image.open(io.BytesIO(data)) as image:
            rgb = image.convert("RGB")
        try:
            inputs = processor(text=prompt, images=rgb,
                               return_tensors="pt")
        except TypeError:
            inputs = processor(prompt, rgb, return_tensors="pt")
        inputs = {k: (v.to(device) if hasattr(v, "to") else v)
                  for k, v in dict(inputs).items()}
        with torch.no_grad():
            generated = model.generate(
                **inputs, max_new_tokens=config.max_new_tokens,
                do_sample=False)
        prompt_len = inputs.get("input_ids", [[]])[0].shape[-1] \
            if "input_ids" in inputs else 0
        trimmed = generated[0][prompt_len:] \
            if generated.shape[-1] > prompt_len else generated[0]
        return processor.batch_decode([trimmed],
                                      skip_special_tokens=True)[0]

    return backend


def _call_vision_backend(backend, data: bytes, prompt: str):
    method = None
    for name in ("describe_frame", "analyze_frame", "describe",
                 "analyze", "caption"):
        candidate = getattr(backend, name, None)
        if callable(candidate):
            method = candidate
            break
    func = method or (backend if callable(backend) else None)
    if func is None:
        raise TypeError("backend vision non callable e senza metodi "
                        "describe/analyze/caption")
    try:
        params = [p for p in inspect.signature(func).parameters.values()
                  if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
        variadic = any(p.kind is p.VAR_POSITIONAL
                       for p in inspect.signature(func).parameters.values())
    except (TypeError, ValueError):
        params, variadic = [None, None], False
    if variadic or len(params) >= 2:
        return func(data, prompt)
    return func(data)


def _parse_vision_output(raw) -> dict:
    """Output vision (dict o testo/JSON) -> evidenze sanitizzate."""
    if isinstance(raw, dict):
        payload = raw
    else:
        text = str(raw or "").strip()
        payload = {}
        match = re.search(r"\{.*\}", text, flags=re.S)
        if match:
            try:
                parsed = json.loads(match.group(0))
                if isinstance(parsed, dict):
                    payload = parsed
            except ValueError:
                payload = {}
        if not payload:
            payload = {"caption": text}
    payload = _strip_identity(payload)
    keywords = payload.get("keywords") or payload.get("tags") or []
    if isinstance(keywords, str):
        keywords = re.split(r"[,;]", keywords)
    return {
        "caption": str(payload.get("caption")
                       or payload.get("description") or "").strip()[:1000],
        "text": str(payload.get("text")
                    or payload.get("visible_text") or "").strip()[:4000],
        "objects": _normalize_objects(payload.get("objects"), "vision"),
        "scene": _clean_label(payload.get("scene")),
        "keywords": [k for k in (_clean_label(k) for k in keywords)
                     if k][:16],
    }


def _run_vision_model(data: bytes, *, config: VisionConfig,
                      vision_model=None, vision_loader=None) -> dict:
    """Esegue il modello vision se configurato/iniettato; mai crash."""
    result = {"used": False, "model_id": config.model_id or None,
              "local_files_only": config.local_files_only,
              "caption": "", "text": "", "objects": [], "scene": "",
              "keywords": []}
    if vision_model is None and not config.configured \
            and vision_loader is None:
        result["note"] = ("nessun modello vision configurato "
                          "(VTOOL_VISION_MODEL vuota): solo evidenze Lens")
        return result
    try:
        backend = vision_model
        if backend is None:
            cache_key = (config.model_id, config.device,
                         config.allow_download)
            backend = _VISION_CACHE.get(cache_key)
            if backend is None:
                loader = vision_loader or _default_vision_loader
                backend = loader(config)
                if backend is None:
                    raise RuntimeError("vision_loader ha restituito None")
                _VISION_CACHE[cache_key] = backend
        parsed = _parse_vision_output(
            _call_vision_backend(backend, data, VISION_PROMPT))
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["note"] = ("modello vision non disponibile in locale "
                          "(nessun download automatico): analisi "
                          "continuata con le sole evidenze Lens")
        return result
    result.update(parsed)
    result["used"] = True
    return result


# ----------------------------------------------------------------------
# Estrazione evidenze dal frame
# ----------------------------------------------------------------------
def extract_frame_features(source, *, filename: str | None = None,
                           max_bytes: int = 10 * 1024 * 1024,
                           ocr: bool = True, ocr_lang: str = "ita+eng",
                           ocr_engine=None, detector=None,
                           face_detector=None, use_yolo: bool = False,
                           vision_model=None, vision_loader=None,
                           vision_config: VisionConfig | None = None,
                           use_vision_model: bool | None = None,
                           env: dict | None = None) -> dict:
    """Evidenze dal frame: testo, oggetti, scena, colori, hash.

    ``source``: bytes dell'upload o percorso. ``detector`` /
    ``ocr_engine`` / ``face_detector`` iniettabili (ricevono i byte).
    Il modello vision parte solo se iniettato, oppure se
    ``use_vision_model`` e' True, oppure (default ``None``) se
    ``VTOOL_VISION_MODEL`` e' configurata; con ``False`` non parte
    mai, nemmeno se configurato.
    """
    data, path_name = _read_source(source, max_bytes)
    if not data:
        raise FrameSearchError("frame vuoto", code="empty")
    config = vision_config or VisionConfig.from_env(env)
    lens = _load_lens()
    if lens is not None:
        try:
            analysis = lens.analyze_image(
                data, ocr=ocr, ocr_lang=ocr_lang, ocr_engine=ocr_engine,
                detector=detector, face_detector=face_detector,
                use_yolo=use_yolo, include_faces=True)
        except Exception as exc:
            code = getattr(exc, "code", "invalid_frame")
            raise FrameSearchError(str(exc), code=code) from exc
        lens_used = True
    else:
        analysis = _fallback_analysis(data, filename or path_name)
        lens_used = False
        if detector is not None:
            try:
                analysis["objects"] = _normalize_objects(
                    detector(data), "injected")
            except Exception as exc:
                analysis["objects_error"] = f"{type(exc).__name__}: {exc}"
        if ocr and ocr_engine is not None:
            try:
                raw = ocr_engine(data)
                text = raw.get("text", "") if isinstance(raw, dict) \
                    else str(raw)
                analysis["ocr"] = {"requested": True, "available": True,
                                   "engine": "injected",
                                   "text": text.strip()}
            except Exception as exc:
                analysis["ocr"] = {"requested": True, "available": False,
                                   "text": "",
                                   "note": f"OCR fallito: {exc}"}
        elif ocr:
            analysis["ocr"] = {"requested": True, "available": False,
                               "text": "",
                               "note": "lens assente e nessun ocr_engine"}

    vision = (_run_vision_model(data, config=config,
                                vision_model=vision_model,
                                vision_loader=vision_loader)
              if use_vision_model is not False else
              {"used": False, "model_id": config.model_id or None,
               "local_files_only": config.local_files_only,
               "caption": "", "text": "", "objects": [], "scene": "",
               "keywords": [],
               "note": "modello vision disattivato dal chiamante"})

    ocr_text = str((analysis.get("ocr") or {}).get("text") or "").strip()
    objects = _merge_objects(
        _normalize_objects(analysis.get("objects"), "lens"),
        vision.get("objects") or [])
    scene = dict(analysis.get("scene") or {})
    if vision.get("scene"):
        scene["vision_label"] = vision["scene"]
    colors = analysis.get("colors") or []
    features = {
        "format": analysis.get("format"),
        "width": analysis.get("width"), "height": analysis.get("height"),
        "bytes": len(data),
        "filename": filename or path_name,
        "sha256": analysis.get("sha256")
        or hashlib.sha256(data).hexdigest(),
        "phash": analysis.get("phash"),
        "lens_used": lens_used,
        "lens_available": bool(analysis.get("available")),
        "text": ocr_text,
        "ocr": {"requested": bool(ocr),
                "available": bool((analysis.get("ocr") or {})
                                  .get("available")),
                "text": ocr_text,
                "note": (analysis.get("ocr") or {}).get("note", "")},
        "vision_text": vision.get("text", ""),
        "caption": vision.get("caption", ""),
        "keywords": vision.get("keywords", []),
        "objects": objects,
        "scene": scene,
        "colors": colors,
        "face_count": int(analysis.get("face_count") or 0),
        "faces_checked": bool(analysis.get("faces_checked", lens_used)),
        "vision_model": {k: vision.get(k) for k in
                         ("used", "model_id", "local_files_only",
                          "note", "error") if vision.get(k) not in
                         (None, "")},
        "privacy": PRIVACY_NOTICE,
    }
    if analysis.get("note"):
        features["note"] = analysis["note"]
    features["summary"] = _features_summary(features)
    features["queries"] = build_frame_queries(features)
    return features


# Alias leggibile per chi chiama dall'esterno.
analyze_frame = extract_frame_features


def _features_summary(features: dict) -> str:
    parts = [f"Frame {str(features.get('format') or '?').upper()} "
             f"{features.get('width')}x{features.get('height')}."]
    scene_label = (features.get("scene") or {}).get("label")
    if scene_label:
        parts.append(f"Scena: {scene_label}.")
    if features.get("caption"):
        parts.append(f"Caption vision: {features['caption'][:200]}")
    labels = [o["label"] for o in features.get("objects") or []]
    if labels:
        parts.append("Oggetti: " + ", ".join(labels[:8]) + ".")
    text = features.get("text") or features.get("vision_text")
    if text:
        parts.append(f"Testo visibile: \"{text[:160]}\".")
    colors = features.get("colors") or []
    if colors:
        parts.append("Colori dominanti: " + ", ".join(
            f"{c.get('name_it')} {c.get('hex')}" for c in colors[:3]) + ".")
    if features.get("face_count"):
        parts.append(f"Volti presenti: {features['face_count']} "
                     "(solo presenza, nessuna identificazione).")
    return " ".join(parts)


# ----------------------------------------------------------------------
# Costruzione query dalle evidenze
# ----------------------------------------------------------------------
def build_frame_queries(features: dict, max_queries: int = 8) -> list[dict]:
    """Query pesate da testo/oggetti/scena/colori/keyword vision.

    Ordine per peso decrescente (testo esatto > keyword > oggetti >
    scena/colore generici), deduplicate, mai query su persone/volti.
    """
    queries, seen = [], set()

    def add(query: str, kind: str, weight: float, reason: str):
        query = re.sub(r"\s+", " ", str(query or "")).strip().lower()
        query = query.strip("\"'“”")
        if len(query) < 3 or query in seen:
            return
        if set(_tokens(query)) <= {"person", "persona", "face", "volto"}:
            return
        seen.add(query)
        queries.append({"query": query[:120], "kind": kind,
                        "weight": round(weight, 3), "reason": reason})

    for field, kind, weight in (("text", "ocr_phrase", 1.0),
                                ("vision_text", "vision_text", 0.9)):
        text = str(features.get(field) or "")
        for line in re.split(r"[\n\r|]+", text):
            words = _keywords(line, limit=10)
            if 2 <= len(words) <= 10:
                add(" ".join(words), kind, weight,
                    "frase di testo visibile nel frame")
        words = _keywords(text, limit=6)
        if len(words) >= 2:
            add(" ".join(words), kind + "_keywords", weight - 0.08,
                "parole chiave dal testo visibile nel frame")
    keywords = [k for k in features.get("keywords") or [] if k]
    if keywords:
        add(" ".join(keywords[:5]), "vision_keywords", 0.78,
            "keyword del modello vision")
        for keyword in keywords[:3]:
            if len(_tokens(keyword)) >= 2:
                add(keyword, "vision_keyword", 0.72,
                    "keyword specifica del modello vision")
    caption_words = _keywords(features.get("caption", ""), limit=6)
    if len(caption_words) >= 3:
        add(" ".join(caption_words), "caption", 0.66,
            "parole chiave dalla caption del modello vision")
    labels = [o["label"] for o in features.get("objects") or []
              if o["label"] not in ("person", "face")]
    unique_labels = list(dict.fromkeys(labels))
    if len(unique_labels) >= 2:
        add(" ".join(unique_labels[:3]), "objects", 0.62,
            "combinazione di oggetti rilevati nel frame")
    for label in unique_labels[:3]:
        add(label, "object", 0.48, "oggetto rilevato nel frame")
    scene = features.get("scene") or {}
    scene_terms = []
    if scene.get("vision_label"):
        scene_terms.append(scene["vision_label"])
    useless = {"testo/documento", "documento o sfondo chiaro",
               "scena generica", "scena molto luminosa",
               "scena notturna o poco illuminata",
               "luce calda/tramonto", "strada/veicoli", "interno",
               "bianco e nero"}
    for tag in scene.get("tags") or []:
        clean = re.sub(r"\(.*?\)", "", str(tag.get("tag", ""))).strip()
        clean = clean.replace("/", " ")
        if clean and "persone" not in clean \
                and str(tag.get("tag", "")) not in useless:
            scene_terms.append(clean)
    for term in dict.fromkeys(scene_terms[:2]):
        if unique_labels:
            add(f"{term} {unique_labels[0]}", "scene_object", 0.45,
                "scena euristica + oggetto principale")
        else:
            add(term, "scene", 0.30, "scena euristica (evidenza debole)")
    colors = [c.get("name_en") for c in features.get("colors") or []
              if c.get("name_en") not in (None, "white", "black", "gray",
                                          "light gray")]
    if colors and unique_labels:
        add(f"{colors[0]} {unique_labels[0]}", "color_object", 0.38,
            "colore dominante + oggetto principale")
    queries.sort(key=lambda q: -q["weight"])
    return queries[:max(1, int(max_queries))]


# ----------------------------------------------------------------------
# Normalizzazione candidati e ranking calibrato
# ----------------------------------------------------------------------
def _field(candidate, *names, default=None):
    for name in names:
        value = candidate.get(name) if isinstance(candidate, dict) \
            else getattr(candidate, name, None)
        if value not in (None, ""):
            return value
    return default


def _normalize_candidate(candidate, provenance: list[dict]) -> dict:
    tags = _field(candidate, "tags", "keywords", default=[]) or []
    if isinstance(tags, str):
        tags = re.split(r"[,;]", tags)
    return {
        "id": str(_field(candidate, "id", default="") or ""),
        "title": str(_field(candidate, "title", "name",
                            default="(senza titolo)")),
        "url": str(_field(candidate, "url", "link", default="") or ""),
        "channel": str(_field(candidate, "channel", "author",
                              "uploader", "creator", default="") or ""),
        "channel_url": str(_field(candidate, "channel_url",
                                  "author_url", "uploader_url",
                                  default="") or ""),
        "platform": str(_field(candidate, "platform", "source",
                               default="") or ""),
        "thumbnail": str(_field(candidate, "thumbnail",
                                "thumbnail_url", default="") or ""),
        "description": str(_field(candidate, "description",
                                  default="") or "")[:600],
        "duration": _field(candidate, "duration"),
        "views": _field(candidate, "views", "view_count"),
        "upload_date": str(_field(candidate, "upload_date",
                                  default="") or ""),
        "tags": [str(t) for t in tags][:20],
        "_phash": _field(candidate, "phash", "dhash"),
        "_thumbnail_bytes": _field(candidate, "thumbnail_bytes",
                                   "data", "bytes"),
        "_colors": _field(candidate, "colors", "dominant_colors"),
        "found_in_queries": provenance,
    }


def _candidate_key(candidate: dict) -> str:
    if candidate["url"]:
        return candidate["url"].rstrip("/").lower()
    if candidate["id"]:
        return f"{candidate['platform']}:{candidate['id']}".lower()
    return (candidate["title"] + "|" + candidate["channel"]).lower()


def _overlap_score(terms, haystack_tokens: set, haystack: str):
    """Frazione di termini presenti; None se non c'e' nulla da cercare."""
    terms = [t for t in dict.fromkeys(terms) if t]
    if not terms:
        return None, []
    hits = [t for t in terms
            if t in haystack or set(_tokens(t)) <= haystack_tokens]
    return round(len(hits) / len(terms), 4), hits


def _hash_evidence(features: dict, candidate: dict):
    """(similarita', distanza) hash frame<->thumbnail, o (None, None)."""
    own = (features.get("phash") or {}).get("dhash")
    if not own:
        return None, None
    cand_hash = candidate.get("_phash")
    if isinstance(cand_hash, dict):
        cand_hash = cand_hash.get("dhash")
    raw = candidate.get("_thumbnail_bytes")
    if not cand_hash and isinstance(raw, (bytes, bytearray)):
        lens = _load_lens()
        if lens is not None:
            try:
                thumb = lens.analyze_image(bytes(raw),
                                           include_faces=False)
                cand_hash = (thumb.get("phash") or {}).get("dhash")
                if not candidate.get("_colors"):
                    candidate["_colors"] = thumb.get("colors")
            except Exception:
                cand_hash = None
    if not cand_hash or len(str(cand_hash)) != len(str(own)):
        return None, None
    try:
        distance = bin(int(str(own), 16) ^ int(str(cand_hash), 16)) \
            .count("1")
    except ValueError:
        return None, None
    bits = len(str(own)) * 4
    return round(1.0 - distance / bits, 4), distance


def _color_evidence(features: dict, candidate: dict):
    own = [c for c in features.get("colors") or [] if c.get("rgb")]
    theirs = []
    for color in candidate.get("_colors") or []:
        if isinstance(color, dict) and color.get("rgb"):
            theirs.append(color)
        elif isinstance(color, dict) and color.get("hex"):
            hx = str(color["hex"]).lstrip("#")
            if len(hx) == 6:
                try:
                    theirs.append({
                        "rgb": [int(hx[i:i + 2], 16) for i in (0, 2, 4)],
                        "fraction": color.get("fraction", 0.1)})
                except ValueError:
                    pass
    if not own or not theirs:
        return None
    total = weight = 0.0
    for color in own:
        best = min(math.dist(color["rgb"], other["rgb"])
                   for other in theirs)
        w = color.get("fraction") or 0.01
        total += best * w
        weight += w
    return round(max(0.0, 1.0 - (total / weight) / 220.0), 4) \
        if weight else None


def _calibrate(raw: float, coverage: float) -> float:
    """Confidenza onesta: compressa, cappata, mai 1.0.

    ``raw`` e' la media pesata delle componenti disponibili,
    ``coverage`` la frazione di peso-evidenza effettivamente
    confrontabile (senza hash thumbnail la copertura cala e con lei
    il tetto pratico). Esempi: testo+oggetti perfetti ma senza hash
    ~0.63-0.72, tutto perfetto con hash identico 0.97 (mai 1.0),
    solo oggetto generico trovato dalle sue stesse query ~0.32,
    sotto la soglia di "probabile".
    """
    raw = max(0.0, min(1.0, raw))
    coverage = max(0.0, min(1.0, coverage))
    value = MAX_CONFIDENCE * (raw ** 1.35) * (0.35 + 0.65 * coverage)
    return round(min(MAX_CONFIDENCE, value), 4)


def _verdict(confidence: float) -> str:
    if confidence >= 0.80:
        return "molto probabile"
    if confidence >= 0.60:
        return "probabile"
    if confidence >= PROBABLE_THRESHOLD:
        return "possibile"
    if confidence >= 0.18:
        return "debole"
    return "molto debole"


def _rank_one(features: dict, candidate: dict) -> dict:
    haystack = " ".join([candidate["title"], candidate["channel"],
                         candidate["description"],
                         " ".join(candidate["tags"])]).lower()
    haystack_tokens = set(_tokens(haystack))
    components: dict[str, float] = {}
    evidence: list[str] = []
    missing: list[str] = []

    hash_sim, hash_dist = _hash_evidence(features, candidate)
    if hash_sim is not None:
        components["hash"] = hash_sim
        if hash_dist is not None and hash_dist <= 6:
            evidence.append(
                f"thumbnail quasi identica al frame (hash percettivo: "
                f"distanza {hash_dist}/64)")
        elif hash_sim >= 0.75:
            evidence.append(
                f"thumbnail visivamente simile (hash: distanza "
                f"{hash_dist}/64)")
        else:
            evidence.append(
                f"thumbnail poco simile (hash: distanza {hash_dist}/64)")
    else:
        missing.append("hash thumbnail non confrontabile")

    for field, key, label in (("text", "ocr_text", "testo OCR"),
                              ("vision_text", "vision_text",
                               "testo letto dal modello vision")):
        terms = _keywords(features.get(field, ""), limit=8)
        score, hits = _overlap_score(terms, haystack_tokens, haystack)
        if score is None and key == "vision_text":
            terms = list(features.get("keywords") or []) \
                + _keywords(features.get("caption", ""), limit=6)
            score, hits = _overlap_score(terms, haystack_tokens, haystack)
            label = "keyword/caption vision"
        if score is not None:
            components[key] = score
            if hits:
                evidence.append(f"{label} in comune: "
                                + ", ".join(hits[:5]))
            else:
                evidence.append(f"nessuna parola del {label} nei "
                                "metadati del candidato")

    labels = [o["label"] for o in features.get("objects") or []
              if o["label"] not in ("person", "face")]
    score, hits = _overlap_score(labels, haystack_tokens, haystack)
    if score is not None:
        components["objects"] = score
        if hits:
            evidence.append("oggetti in comune: " + ", ".join(hits[:5]))

    scene_terms = []
    scene = features.get("scene") or {}
    if scene.get("vision_label"):
        scene_terms.append(scene["vision_label"])
    color_names = [c.get("name_en") for c in features.get("colors") or []
                   if c.get("name_en")]
    color_score = _color_evidence(features, candidate)
    scene_score, scene_hits = _overlap_score(
        scene_terms + color_names[:2], haystack_tokens, haystack)
    # Scena/colore assenti dai metadati NON sono evidenza negativa
    # (i titoli raramente dicono "rosso"): componente solo se c'e'
    # una palette thumbnail da confrontare o un match reale.
    scene_parts = [s for s in (color_score,
                               scene_score if scene_hits else None)
                   if s is not None]
    if scene_parts:
        components["scene_colors"] = round(
            sum(scene_parts) / len(scene_parts), 4)
        if color_score is not None and color_score >= 0.7:
            evidence.append("palette colori thumbnail simile al frame")
        if scene_hits:
            evidence.append("scena/colore in comune: "
                            + ", ".join(scene_hits[:3]))

    provenance = candidate.get("found_in_queries") or []
    if provenance:
        best = max(p["weight"] / (1.0 + 0.35 * p.get("rank", 0))
                   for p in provenance)
        breadth = min(1.0, len({p["query"] for p in provenance}) / 3.0)
        title_tokens = set(_tokens(candidate["title"]))
        query_hits = []
        for entry in provenance:
            terms = _tokens(entry["query"])
            if terms:
                query_hits.append(
                    sum(1 for t in terms if t in title_tokens)
                    / len(terms))
        title_match = max(query_hits) if query_hits else 0.0
        components["query_match"] = round(
            max(0.0, min(1.0, 0.45 * best + 0.25 * breadth
                         + 0.30 * title_match)), 4)
        evidence.append(
            f"trovato da {len({p['query'] for p in provenance})} "
            f"query derivate dal frame (miglior rango "
            f"{min(p.get('rank', 0) for p in provenance) + 1})")

    available_weight = sum(_EVIDENCE_WEIGHTS[k] for k in components)
    raw = (sum(components[k] * _EVIDENCE_WEIGHTS[k] for k in components)
           / available_weight) if available_weight else 0.0
    coverage = available_weight  # i pesi sommano a 1.0
    confidence = _calibrate(raw, coverage)
    ranked = {k: v for k, v in candidate.items()
              if not k.startswith("_")}
    ranked.update({
        "confidence": confidence,
        "confidence_percent": round(confidence * 100, 1),
        "verdict": _verdict(confidence),
        "raw_score": round(raw, 4),
        "evidence_coverage": round(coverage, 4),
        "components": {k: round(v, 4) for k, v in components.items()},
        "hash_distance": hash_dist,
        "evidence": evidence,
        "missing_evidence": missing,
        "explanation": _explain(confidence, evidence, missing),
    })
    return ranked


def _explain(confidence: float, evidence: list, missing: list) -> str:
    text = (f"Confidenza {confidence:.0%} ({_verdict(confidence)}; "
            f"tetto {MAX_CONFIDENCE:.0%}, mai 100%): "
            + ("; ".join(evidence) if evidence
               else "nessuna evidenza positiva"))
    if missing:
        text += ". Evidenze mancanti: " + ", ".join(missing)
    return text + "."


def rank_candidates(features: dict, candidates) -> list[dict]:
    """Ordina candidati (dict/oggetti, con eventuale provenienza).

    Ogni candidato puo' portare ``found_in_queries`` (lista di
    ``{query, weight, rank}``); senza, la componente query_match non
    e' disponibile e la confidenza ne risente onestamente. Se i primi
    due sono quasi pari, la confidenza di entrambi viene ridotta:
    l'ambiguita' e' parte della calibrazione.
    """
    normalized = []
    for candidate in candidates or []:
        if isinstance(candidate, dict) and "found_in_queries" in candidate \
                and "title" in candidate and "_phash" in candidate:
            normalized.append(candidate)
        else:
            provenance = []
            if isinstance(candidate, dict):
                provenance = candidate.get("found_in_queries") or []
            normalized.append(_normalize_candidate(candidate, provenance))
    ranked = [_rank_one(features, c) for c in normalized]
    ranked.sort(key=lambda c: -c["confidence"])
    if len(ranked) >= 2:
        gap = ranked[0]["confidence"] - ranked[1]["confidence"]
        if gap < 0.03:
            factor, note = 0.90, "quasi pari col candidato successivo"
        elif gap < 0.08:
            factor, note = 0.95, "vicino al candidato successivo"
        else:
            factor, note = 1.0, ""
        if factor < 1.0:
            for entry in ranked[:2]:
                entry["confidence"] = round(
                    min(MAX_CONFIDENCE, entry["confidence"] * factor), 4)
                entry["confidence_percent"] = round(
                    entry["confidence"] * 100, 1)
                entry["verdict"] = _verdict(entry["confidence"])
                entry["evidence"].append(
                    f"ambiguita': {note}, confidenza ridotta")
                entry["explanation"] = _explain(
                    entry["confidence"], entry["evidence"],
                    entry["missing_evidence"])
            ranked.sort(key=lambda c: -c["confidence"])
    return ranked


def _probable_author(ranked: list[dict]) -> dict | None:
    """Autore probabile dai soli metadati canale dei candidati."""
    by_channel: dict[str, dict] = {}
    for entry in ranked:
        channel = entry.get("channel", "").strip()
        if not channel:
            continue
        group = by_channel.setdefault(channel.lower(), {
            "name": channel, "channel_url": entry.get("channel_url", ""),
            "platform": entry.get("platform", ""),
            "best_confidence": 0.0, "supporting_videos": []})
        group["best_confidence"] = max(group["best_confidence"],
                                       entry["confidence"])
        group["supporting_videos"].append(
            {"title": entry["title"], "url": entry["url"],
             "confidence": entry["confidence"]})
        if not group["channel_url"] and entry.get("channel_url"):
            group["channel_url"] = entry["channel_url"]
    if not by_channel:
        return None
    best = max(by_channel.values(), key=lambda g: g["best_confidence"])
    support = len(best["supporting_videos"])
    # Piu' video dello stesso canale tra i candidati rafforzano di
    # poco; l'autore non puo' mai essere piu' certo del video migliore.
    confidence = round(min(MAX_CONFIDENCE,
                           best["best_confidence"]
                           * (1.0 if support == 1 else 1.03)), 4)
    if best["best_confidence"] < PROBABLE_THRESHOLD:
        return None
    return {
        "name": best["name"], "channel_url": best["channel_url"],
        "platform": best["platform"],
        "confidence": round(min(MAX_CONFIDENCE, confidence), 4),
        "confidence_percent": round(min(MAX_CONFIDENCE, confidence)
                                    * 100, 1),
        "verdict": _verdict(confidence),
        "supporting_videos": best["supporting_videos"][:5],
        "evidence": [
            f"canale dichiarato dalla piattaforma per il video "
            f"candidato migliore (confidenza "
            f"{best['best_confidence']:.0%})",
            f"{support} video di questo canale tra i candidati",
            "nessuna identificazione dal volto: solo metadati"],
    }


# ----------------------------------------------------------------------
# Ricerca: providers/core di default, search_fn iniettabile
# ----------------------------------------------------------------------
def _call_search_fn(search_fn, query: str, limit: int, sites):
    try:
        params = [p for p in inspect.signature(search_fn).parameters
                  .values()
                  if p.kind in (p.POSITIONAL_ONLY,
                                p.POSITIONAL_OR_KEYWORD)]
        variadic = any(p.kind is p.VAR_POSITIONAL for p in
                       inspect.signature(search_fn).parameters.values())
    except (TypeError, ValueError):
        params, variadic = [None, None], False
    if variadic or len(params) >= 3:
        return search_fn(query, limit, sites)
    if len(params) == 2:
        return search_fn(query, limit)
    return search_fn(query)


def _default_search(query: str, limit: int, sites, backend: str):
    """providers.search_all, con fallback core.search se assente."""
    errors = {}
    if backend in ("auto", "providers"):
        try:
            providers = importlib.import_module(
                f"{__package__}.providers" if __package__
                else "vtool.providers")
            return providers.search_all(query, sites=sites, limit=limit)
        except Exception as exc:
            errors["providers"] = f"{type(exc).__name__}: {exc}"
            if backend == "providers":
                return [], errors
    core = importlib.import_module(
        f"{__package__}.core" if __package__ else "vtool.core")
    return core.search(query, limit=limit, sites=sites), errors


def search_frame(source, *, search_fn=None, search_backend: str = "auto",
                 sites=None, limit: int = 10, max_search_queries: int = 5,
                 thumbnail_fetcher=None, max_thumbnail_fetches: int = 12,
                 features: dict | None = None, **extract_kwargs) -> dict:
    """Dal frame ai video/autore probabili, con evidenze spiegate.

    ``thumbnail_fetcher(url) -> bytes`` opzionale: se fornito, le
    thumbnail dei migliori candidati preliminari vengono confrontate
    per hash percettivo (senza, quella componente resta mancante e la
    confidenza lo dichiara). Nessuna rete oltre a quella di ricerca e
    dell'eventuale fetcher esplicitamente passato.
    """
    if features is None:
        features = extract_frame_features(source, **extract_kwargs)
    queries = features.get("queries") or build_frame_queries(features)
    used_queries = queries[:max(1, int(max_search_queries))]
    per_query = max(5, min(20, int(limit) * 2))
    errors: dict[str, str] = {}
    pool: dict[str, dict] = {}

    if not used_queries:
        errors["frame"] = ("evidenze insufficienti per costruire query "
                           "(niente testo/oggetti/scena utili)")
    for query_info in used_queries:
        query = query_info["query"]
        try:
            if search_fn is not None:
                outcome = _call_search_fn(search_fn, query, per_query,
                                          sites)
            else:
                outcome = _default_search(query, per_query, sites,
                                          search_backend)
        except Exception as exc:
            errors[query] = f"{type(exc).__name__}: {exc}"
            continue
        if isinstance(outcome, tuple) and len(outcome) == 2:
            found, found_errors = outcome
            for key, value in (found_errors or {}).items():
                errors[f"{query} [{key}]"] = str(value)
        else:
            found = outcome
        for rank, candidate in enumerate(found or []):
            provenance = [{"query": query, "kind": query_info["kind"],
                           "weight": query_info["weight"], "rank": rank}]
            normalized = _normalize_candidate(candidate, provenance)
            key = _candidate_key(normalized)
            existing = pool.get(key)
            if existing is None:
                pool[key] = normalized
            else:
                existing["found_in_queries"].extend(provenance)
                for field_name, value in normalized.items():
                    if field_name != "found_in_queries" \
                            and not existing.get(field_name) and value:
                        existing[field_name] = value

    candidates = list(pool.values())
    if thumbnail_fetcher is not None and candidates:
        preliminary = rank_candidates(features, candidates)
        by_key = {_candidate_key(c): c for c in candidates}
        fetched = 0
        for entry in preliminary:
            if fetched >= max(0, int(max_thumbnail_fetches)):
                break
            candidate = by_key.get(_candidate_key(entry))
            if candidate is None or candidate.get("_thumbnail_bytes") \
                    or candidate.get("_phash") \
                    or not candidate.get("thumbnail"):
                continue
            try:
                raw = thumbnail_fetcher(candidate["thumbnail"])
            except Exception as exc:
                errors[f"thumbnail {candidate['thumbnail']}"] = \
                    f"{type(exc).__name__}: {exc}"
                continue
            fetched += 1
            if isinstance(raw, (bytes, bytearray)) and raw:
                candidate["_thumbnail_bytes"] = bytes(raw)

    ranked = rank_candidates(features, candidates)[:max(1, int(limit))]
    top = ranked[0] if ranked else None
    probable_video = top if top and top["confidence"] \
        >= PROBABLE_THRESHOLD else None
    probable_author = _probable_author(ranked) if probable_video else None
    if probable_video:
        summary = (
            f"Video piu' probabile: \"{top['title']}\""
            + (f" di {top['channel']}" if top["channel"] else "")
            + f" — confidenza {top['confidence']:.0%} "
              f"({top['verdict']}, mai 100%). " + top["explanation"])
    elif top:
        summary = (
            f"Nessun video abbastanza probabile: il migliore "
            f"(\"{top['title']}\") e' al {top['confidence']:.0%} "
            f"({top['verdict']}), sotto la soglia "
            f"{PROBABLE_THRESHOLD:.0%}. Servono evidenze piu' forti "
            "(testo nel frame, thumbnail confrontabile, altro frame).")
    else:
        summary = ("Nessun candidato trovato: evidenze del frame "
                   "insufficienti o ricerca senza risultati.")
    return {
        "frame": features,
        "queries": queries,
        "queries_used": used_queries,
        "candidates": ranked,
        "probable_video": probable_video,
        "probable_author": probable_author,
        "confidence": top["confidence"] if top else 0.0,
        "verdict": top["verdict"] if top else "nessun candidato",
        "summary": summary,
        "errors": errors,
        "privacy": PRIVACY_NOTICE,
        "note": ("confidenza calibrata sulle evidenze disponibili e "
                 f"cappata a {MAX_CONFIDENCE:.0%}: un frame puo' venire "
                 "da copie/reaction/re-upload, verifica sempre il "
                 "video prima di attribuirlo"),
    }


# Alias descrittivo.
find_video_from_frame = search_frame
search_from_frame = search_frame  # alias usato da CLI/video_analysis
