"""Lens locale: analisi immagine, ricerca per immagine e chat sull'immagine.

Equivalente *locale* e trasparente di un "Google Lens": tutto gira sulla
macchina dell'utente, nessuna immagine viene inviata a servizi esterni
da questo modulo (la ricerca testuale derivata puo' usare i provider
gia' esistenti di VTool, solo se il chiamante la richiede).

Cosa fa
-------
1. **Validazione upload** — limiti espliciti di byte, dimensioni e
   megapixel (anti decompression-bomb), formato rilevato dai magic
   bytes (mai dall'estensione dichiarata).
2. **Analisi immagine** — formato/dimensioni/orientamento, colori
   dominanti con nome IT/EN, luminosita'/contrasto/saturazione,
   nitidezza e densita' bordi, istogramma, entropia, griglia 3x3 dei
   colori (per rispondere "cosa c'e' in alto a sinistra?"), EXIF
   sicuro (GPS sempre escluso), scena euristica dichiarata come tale.
3. **Oggetti** — detector iniettabile (test/offline) oppure YOLOv5 di
   ``vtool.vision`` solo su richiesta esplicita (``use_yolo=True``):
   classi generiche COCO con confidenza e box normalizzate.
4. **Testo OCR opzionale** — ``pytesseract`` importato in modo lazy
   solo se ``ocr=True``; senza, il risultato dichiara l'assenza.
5. **Hash percettivo** — dHash + aHash a 64 bit, distanza di Hamming,
   similarita' e rilevamento duplicati/quasi-duplicati.
6. **Ricerca per immagine** — query testuali costruite da oggetti,
   testo OCR, scena e colori; candidati (forniti, da ``search_fn``
   iniettabile o dai provider immagini di VTool) riordinati per
   similarita' di hash + overlap testuale/oggetti/colori, con
   punteggio scomposto e spiegabile.
7. **Chatbot sull'immagine** — risposte deterministiche in italiano
   (con qualche intent inglese) basate *solo* sull'analisi: descrive,
   elenca colori/oggetti/testo, spiega qualita' e scena, propone
   query di ricerca. Se un dato non c'e', lo dice: non inventa.

PRIVACY — NESSUNA IDENTIFICAZIONE DI PERSONE
--------------------------------------------
Questo modulo non fa riconoscimento facciale e non identifica nessuno:
niente embedding, niente confronti con volti noti, niente nomi. Se
OpenCV e' presente (o un ``face_detector`` viene iniettato) i volti
vengono solo *contati e localizzati* come presenza generica, e
qualsiasi campo di identita' restituito da un detector esterno viene
rimosso prima di entrare nel risultato. Le coordinate GPS EXIF non
vengono mai lette ne' restituite.

Dipendenze: solo stdlib obbligatoria. Pillow (PIL) e' opzionale ma
consigliata: senza, resta un fallback stdlib che legge formato e
dimensioni dagli header PNG/JPEG/GIF/BMP/WebP. OpenCV e pytesseract
sono opzionali e importati lazy.
"""
from __future__ import annotations

import hashlib
import importlib.util
import io
import math
import re
import shutil
import struct
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

PRIVACY_NOTICE = (
    "Nessuna identificazione di persone: i volti, se rilevati, sono "
    "solo contati/localizzati come presenza generica. Nessun "
    "riconoscimento facciale, nessun embedding, nessuna coordinata "
    "GPS EXIF.")

SUPPORTED_FORMATS = ("png", "jpeg", "gif", "bmp", "webp")
_EXT_TO_FORMAT = {".png": "png", ".jpg": "jpeg", ".jpeg": "jpeg",
                  ".gif": "gif", ".bmp": "bmp", ".webp": "webp"}
# Campi che un detector esterno non deve mai far entrare nel risultato.
_IDENTITY_KEYS = frozenset({
    "name", "identity", "person_id", "person_name", "face_id",
    "embedding", "embeddings", "template", "biometric", "age",
    "gender", "ethnicity", "race", "emotion"})


class LensError(ValueError):
    """Errore di validazione/decodifica con codice macchina ``code``."""

    def __init__(self, message: str, code: str = "invalid_image"):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class UploadLimits:
    """Limiti upload: oltre questi l'immagine viene rifiutata."""

    max_bytes: int = 10 * 1024 * 1024      # 10 MiB
    max_pixels: int = 40_000_000           # 40 MP (anti zip-bomb pixel)
    max_dimension: int = 8192              # lato massimo in px
    min_dimension: int = 1
    max_ocr_chars: int = 20_000


DEFAULT_LIMITS = UploadLimits()


def available() -> dict:
    """Stato dipendenze opzionali, senza importare quelle pesanti."""
    return {
        "pil": importlib.util.find_spec("PIL") is not None,
        "opencv": importlib.util.find_spec("cv2") is not None,
        "pytesseract": importlib.util.find_spec("pytesseract") is not None,
        "tesseract_binary": shutil.which("tesseract") is not None,
        "privacy": PRIVACY_NOTICE,
    }


# ----------------------------------------------------------------------
# Formato e dimensioni da header (fallback stdlib, niente PIL)
# ----------------------------------------------------------------------
def sniff_format(data: bytes) -> str:
    """Formato dai magic bytes: png|jpeg|gif|bmp|webp|unknown."""
    data = data or b""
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


def header_dimensions(data: bytes, fmt: str | None = None):
    """(width, height) dagli header, senza decodificare i pixel."""
    data = data or b""
    fmt = fmt or sniff_format(data)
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


def _check_dimensions(width, height, limits: UploadLimits) -> None:
    if not width or not height:
        raise LensError("dimensioni immagine non leggibili dall'header",
                        code="unreadable_dimensions")
    if width < limits.min_dimension or height < limits.min_dimension:
        raise LensError(f"immagine troppo piccola: {width}x{height}",
                        code="too_small")
    if width > limits.max_dimension or height > limits.max_dimension:
        raise LensError(
            f"lato oltre il limite {limits.max_dimension}px: "
            f"{width}x{height}", code="dimension_too_large")
    if width * height > limits.max_pixels:
        raise LensError(
            f"troppi pixel: {width * height} > {limits.max_pixels} "
            "(possibile decompression bomb)", code="too_many_pixels")


def validate_upload(data: bytes, filename: str | None = None,
                    limits: UploadLimits = DEFAULT_LIMITS) -> dict:
    """Valida un upload; solleva LensError con ``code`` se rifiutato.

    Il formato viene dai magic bytes: un'estensione incoerente viene
    segnalata (``extension_mismatch``) ma non decide il formato.
    """
    if not data:
        raise LensError("file vuoto", code="empty")
    if len(data) > limits.max_bytes:
        raise LensError(
            f"file troppo grande: {len(data)} byte > {limits.max_bytes}",
            code="too_large")
    fmt = sniff_format(data)
    if fmt not in SUPPORTED_FORMATS:
        raise LensError(
            "formato non supportato (attesi PNG/JPEG/GIF/BMP/WebP)",
            code="unsupported_format")
    width, height = header_dimensions(data, fmt)
    _check_dimensions(width, height, limits)
    declared = _EXT_TO_FORMAT.get(
        Path(filename).suffix.lower()) if filename else None
    return {"ok": True, "format": fmt, "width": width, "height": height,
            "bytes": len(data), "megapixels": round(width * height / 1e6, 3),
            "declared_format": declared,
            "extension_mismatch": bool(declared and declared != fmt),
            "limits": {"max_bytes": limits.max_bytes,
                       "max_pixels": limits.max_pixels,
                       "max_dimension": limits.max_dimension}}


def _read_source(source, limits: UploadLimits) -> tuple[bytes, str | None]:
    """Normalizza bytes | percorso in (bytes, filename)."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        data = bytes(source)
        if len(data) > limits.max_bytes:
            raise LensError(
                f"file troppo grande: {len(data)} byte > "
                f"{limits.max_bytes}", code="too_large")
        return data, None
    path = Path(source).expanduser()
    if not path.is_file():
        raise LensError(f"file non trovato: {path}", code="not_found")
    if path.stat().st_size > limits.max_bytes:
        raise LensError(
            f"file troppo grande: {path.stat().st_size} byte > "
            f"{limits.max_bytes}", code="too_large")
    return path.read_bytes(), path.name


# ----------------------------------------------------------------------
# Colori
# ----------------------------------------------------------------------
def _rgb_to_hsv(r: int, g: int, b: int) -> tuple[float, float, float]:
    r, g, b = r / 255.0, g / 255.0, b / 255.0
    mx, mn = max(r, g, b), min(r, g, b)
    diff = mx - mn
    if diff == 0:
        hue = 0.0
    elif mx == r:
        hue = (60 * ((g - b) / diff) + 360) % 360
    elif mx == g:
        hue = 60 * ((b - r) / diff) + 120
    else:
        hue = 60 * ((r - g) / diff) + 240
    sat = 0.0 if mx == 0 else diff / mx
    return hue, sat, mx


def color_name(rgb) -> tuple[str, str]:
    """Nome colore (italiano, inglese) da una terna RGB 0..255."""
    r, g, b = (max(0, min(255, int(c))) for c in rgb[:3])
    hue, sat, val = _rgb_to_hsv(r, g, b)
    if val < 0.12:
        return "nero", "black"
    if sat < 0.10:
        if val > 0.92:
            return "bianco", "white"
        return ("grigio chiaro", "light gray") if val > 0.6 \
            else ("grigio", "gray")
    if hue < 15 or hue >= 345:
        return ("rosa", "pink") if val > 0.85 and sat < 0.45 \
            else ("rosso", "red")
    if hue < 45:
        if val < 0.55 and sat > 0.35:
            return "marrone", "brown"
        return ("beige", "beige") if sat < 0.35 else ("arancione", "orange")
    if hue < 70:
        return "giallo", "yellow"
    if hue < 165:
        return "verde", "green"
    if hue < 200:
        return "azzurro", "cyan"
    if hue < 260:
        return "blu", "blue"
    if hue < 320:
        return "viola", "purple"
    return "rosa", "pink"


def _color_entry(rgb, fraction: float) -> dict:
    r, g, b = (max(0, min(255, int(round(c)))) for c in rgb[:3])
    name_it, name_en = color_name((r, g, b))
    return {"hex": f"#{r:02x}{g:02x}{b:02x}", "rgb": [r, g, b],
            "name_it": name_it, "name_en": name_en,
            "fraction": round(float(fraction), 4)}


def dominant_colors(image, k: int = 5) -> list[dict]:
    """Colori dominanti di un'immagine PIL (quantizzazione mediancut)."""
    k = max(1, min(12, int(k)))
    small = image.convert("RGB").copy()
    small.thumbnail((128, 128))
    try:
        quantized = small.quantize(colors=k, method=0)  # MEDIANCUT
        palette = quantized.getpalette() or []
        counts = Counter(quantized.getdata())
        total = sum(counts.values()) or 1
        entries = []
        for idx, count in counts.most_common(k):
            rgb = palette[idx * 3:idx * 3 + 3]
            if len(rgb) == 3:
                entries.append(_color_entry(rgb, count / total))
        if entries:
            return entries
    except Exception:
        pass
    # Fallback: bucket RGB a passi di 32 con media reale del bucket.
    buckets: dict[tuple, list] = {}
    pixels = list(small.getdata())
    for r, g, b in pixels:
        key = (r // 32, g // 32, b // 32)
        acc = buckets.setdefault(key, [0, 0, 0, 0])
        acc[0] += r; acc[1] += g; acc[2] += b; acc[3] += 1
    total = len(pixels) or 1
    ranked = sorted(buckets.values(), key=lambda a: -a[3])[:k]
    return [_color_entry((a[0] / a[3], a[1] / a[3], a[2] / a[3]),
                         a[3] / total) for a in ranked]


# ----------------------------------------------------------------------
# Hash percettivo
# ----------------------------------------------------------------------
def _gray_matrix(image, width: int, height: int) -> list[list[int]]:
    small = image.convert("L").resize((width, height))
    data = list(small.getdata())
    return [data[y * width:(y + 1) * width] for y in range(height)]


def perceptual_hash(image) -> dict:
    """dHash e aHash a 64 bit (hex 16 cifre) da un'immagine PIL.

    dHash confronta pixel adiacenti (robusto a luminosita'/contrasto),
    aHash confronta con la media: insieme distinguono bene duplicati
    e ritagli leggeri da immagini diverse.
    """
    dmat = _gray_matrix(image, 9, 8)
    dbits = "".join("1" if dmat[y][x] > dmat[y][x + 1] else "0"
                    for y in range(8) for x in range(8))
    amat = _gray_matrix(image, 8, 8)
    flat = [v for row in amat for v in row]
    mean = sum(flat) / len(flat)
    abits = "".join("1" if v >= mean else "0" for v in flat)
    return {"dhash": f"{int(dbits, 2):016x}",
            "ahash": f"{int(abits, 2):016x}", "bits": 64}


def hamming_distance(hash_a: str, hash_b: str) -> int | None:
    """Bit diversi tra due hash hex della stessa lunghezza, o None."""
    try:
        a, b = int(str(hash_a), 16), int(str(hash_b), 16)
    except (TypeError, ValueError):
        return None
    if len(str(hash_a)) != len(str(hash_b)):
        return None
    return bin(a ^ b).count("1")


def hash_similarity(hash_a: str, hash_b: str) -> float | None:
    """Similarita' in [0,1]: 1 = identici, 0 = opposti in ogni bit."""
    dist = hamming_distance(hash_a, hash_b)
    if dist is None:
        return None
    return round(1.0 - dist / (len(str(hash_a)) * 4), 4)


def _palette_distance(colors_a, colors_b) -> float | None:
    """Distanza media RGB tra palette (0 identiche), pesata sulle quote."""
    if not colors_a or not colors_b:
        return None
    total, weight = 0.0, 0.0
    for ca in colors_a:
        best = min(math.dist(ca["rgb"], cb["rgb"]) for cb in colors_b)
        w = ca.get("fraction", 0.0) or 0.01
        total += best * w
        weight += w
    return round(total / weight, 2) if weight else None


# ----------------------------------------------------------------------
# Oggetti e volti (presenza soltanto)
# ----------------------------------------------------------------------
def _clamp01(value, default=None):
    try:
        return round(max(0.0, min(1.0, float(value))), 4)
    except (TypeError, ValueError):
        return default


def normalize_detections(raw, kind: str = "object") -> list[dict]:
    """Normalizza detection esterne rimuovendo campi di identita'.

    Accetta dict con label/class/name generico, confidence/score e box
    (x,y,w,h normalizzati oppure bbox [x1,y1,x2,y2]). Qualsiasi chiave
    di identita'/biometria viene scartata: qui entrano solo classi
    generiche e, per i volti, la sola presenza.
    """
    out = []
    for item in raw or []:
        if not isinstance(item, dict):
            continue
        clean = {k: v for k, v in item.items()
                 if str(k).lower() not in _IDENTITY_KEYS}
        label = str(clean.get("label") or clean.get("class")
                    or clean.get("category") or "").strip().lower()
        if kind == "face":
            label = "face"
        if not label:
            continue
        box = None
        bbox = clean.get("bbox") or clean.get("box")
        if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            x1, y1, x2, y2 = (_clamp01(v, 0.0) for v in bbox)
            box = {"x": x1, "y": y1, "w": round(max(0.0, x2 - x1), 4),
                   "h": round(max(0.0, y2 - y1), 4)}
        elif all(k in clean for k in ("x", "y", "w", "h")):
            box = {k: _clamp01(clean[k], 0.0) for k in ("x", "y", "w", "h")}
        entry = {"label": label,
                 "confidence": _clamp01(clean.get("confidence",
                                                  clean.get("score"))),
                 "box": box}
        if kind == "face":
            entry["presence_only"] = True
        out.append(entry)
    out.sort(key=lambda e: -(e["confidence"] or 0.0))
    return out[:64]


def _opencv_faces(data: bytes) -> list[dict] | None:
    """Presenza volti via Haar OpenCV; None se OpenCV assente/fallisce."""
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None
    try:
        img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8),
                           cv2.IMREAD_COLOR)
        if img is None:
            return []
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        if cascade.empty():
            return []
        h, w = gray.shape[:2]
        boxes = cascade.detectMultiScale(gray, scaleFactor=1.1,
                                         minNeighbors=5, minSize=(24, 24))
        return normalize_detections(
            [{"x": int(x) / w, "y": int(y) / h, "w": int(bw) / w,
              "h": int(bh) / h} for x, y, bw, bh in boxes], kind="face")
    except Exception:
        return None


def _yolo_objects(data: bytes) -> list[dict]:
    """Oggetti COCO via vtool.vision (solo su richiesta esplicita)."""
    try:
        import cv2
        import numpy as np
        from . import vision
    except ImportError:
        return []
    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8),
                       cv2.IMREAD_COLOR)
    if img is None:
        return []
    result = vision.analyze_image(img)
    return normalize_detections(result.get("detections") or [])


# ----------------------------------------------------------------------
# OCR opzionale (pytesseract lazy)
# ----------------------------------------------------------------------
def extract_text(source, lang: str = "ita+eng", ocr_engine=None,
                 limits: UploadLimits = DEFAULT_LIMITS) -> dict:
    """OCR opzionale: motore iniettabile o pytesseract importato lazy.

    ``ocr_engine`` riceve i byte e restituisce testo (o dict con
    ``text``). Senza motore disponibile non solleva: dichiara
    ``available=False`` cosi' la chat non inventa testo letto.
    """
    data, _name = _read_source(source, limits)
    validate_upload(data, limits=limits)
    if ocr_engine is not None:
        try:
            raw = ocr_engine(data)
            text = raw.get("text", "") if isinstance(raw, dict) else str(raw)
            return {"available": True, "engine": "injected", "lang": lang,
                    "text": text.strip()[:limits.max_ocr_chars],
                    "truncated": len(text) > limits.max_ocr_chars}
        except Exception as exc:
            return {"available": False, "engine": "injected", "lang": lang,
                    "text": "", "note": f"OCR fallito: {type(exc).__name__}"}
    try:
        import pytesseract  # lazy: solo quando l'OCR e' richiesto
        from PIL import Image
    except ImportError:
        return {"available": False, "engine": "pytesseract", "lang": lang,
                "text": "",
                "note": "pytesseract/Pillow assenti: OCR non eseguito"}
    try:
        with Image.open(io.BytesIO(data)) as img:
            text = pytesseract.image_to_string(img, lang=lang)
    except Exception as exc:
        return {"available": False, "engine": "pytesseract", "lang": lang,
                "text": "", "note": f"OCR fallito: {type(exc).__name__}: {exc}"}
    return {"available": True, "engine": "pytesseract", "lang": lang,
            "text": text.strip()[:limits.max_ocr_chars],
            "truncated": len(text) > limits.max_ocr_chars}


# ----------------------------------------------------------------------
# Analisi completa
# ----------------------------------------------------------------------
def _safe_exif(image) -> dict:
    """Subset EXIF sicuro: mai GPS, mai seriali/identificativi."""
    out = {}
    try:
        exif = image.getexif() or {}
    except Exception:
        return out
    wanted = {271: "make", 272: "model", 306: "datetime",
              36867: "datetime_original", 274: "orientation",
              33434: "exposure_time", 33437: "f_number",
              34855: "iso", 37386: "focal_length_mm"}
    for tag, name in wanted.items():
        if tag in exif:
            value = exif[tag]
            out[name] = float(value) if hasattr(value, "numerator") \
                and getattr(value, "denominator", 1) else str(value)[:64]
    out["gps_excluded"] = True
    return out


def _pixel_stats(image) -> dict:
    """Statistiche pixel su copia ridotta: veloce anche su 40 MP."""
    rgb = image.convert("RGB").copy()
    rgb.thumbnail((256, 256))
    pixels = list(rgb.getdata())
    n = len(pixels) or 1
    gray = [(r * 299 + g * 587 + b * 114) // 1000 for r, g, b in pixels]
    mean = sum(gray) / n
    variance = sum((v - mean) ** 2 for v in gray) / n
    hist = [0] * 16
    for v in gray:
        hist[min(15, v // 16)] += 1
    entropy = -sum((c / n) * math.log2(c / n) for c in hist if c)
    sat_sum = blue = green = warm = white = dark = 0.0
    for r, g, b in pixels:
        hue, sat, val = _rgb_to_hsv(r, g, b)
        sat_sum += sat
        if sat > 0.25 and 190 <= hue <= 260:
            blue += 1
        if sat > 0.25 and 70 <= hue <= 165:
            green += 1
        if sat > 0.30 and (hue < 55 or hue >= 330):
            warm += 1
        if val > 0.92 and sat < 0.12:
            white += 1
        if val < 0.18:
            dark += 1
    w, h = rgb.size
    grads, edge_hits, cx, cy, cweight = [], 0, 0.0, 0.0, 0.0
    for y in range(h):
        row = gray[y * w:(y + 1) * w]
        for x in range(w - 1):
            grad = abs(row[x + 1] - row[x])
            grads.append(grad)
            if grad > 32:
                edge_hits += 1
                cx += x * grad; cy += y * grad; cweight += grad
    sharpness = sum(grads) / len(grads) if grads else 0.0
    # Griglia 3x3: colore medio per cella, per le domande di posizione.
    grid = []
    for gy in range(3):
        cells = []
        for gx in range(3):
            cell = [pixels[y * w + x]
                    for y in range(gy * h // 3, max(gy * h // 3 + 1,
                                                     (gy + 1) * h // 3))
                    for x in range(gx * w // 3, max(gx * w // 3 + 1,
                                                     (gx + 1) * w // 3))]
            avg = tuple(sum(p[i] for p in cell) / len(cell)
                        for i in range(3))
            cells.append(_color_entry(avg, 1.0 / 9))
        grid.append(cells)
    return {
        "brightness": round(mean / 255.0, 4),
        "contrast": round(math.sqrt(variance) / 255.0, 4),
        "saturation": round(sat_sum / n, 4),
        "sharpness": round(sharpness, 3),
        "edge_density": round(edge_hits / len(grads), 4) if grads else 0.0,
        "histogram": [round(c / n, 4) for c in hist],
        "entropy_bits": round(entropy, 3),
        "is_grayscale": (sat_sum / n) < 0.02,
        "fractions": {"blue": round(blue / n, 4),
                      "green": round(green / n, 4),
                      "warm": round(warm / n, 4),
                      "white": round(white / n, 4),
                      "dark": round(dark / n, 4)},
        "edge_centroid": ({"x": round(cx / cweight / max(1, w), 4),
                           "y": round(cy / cweight / max(1, h), 4)}
                          if cweight else None),
        "grid_3x3": grid,
    }


def _scene_heuristics(stats: dict, objects: list, ocr_text: str) -> dict:
    """Scena euristica da colori/statistiche: dichiarata, non certa."""
    fr = stats.get("fractions") or {}
    tags = []

    def add(tag, confidence, reason):
        tags.append({"tag": tag,
                     "confidence": round(max(0.0, min(0.95, confidence)), 3),
                     "reason": reason, "heuristic": True})

    if ocr_text.strip():
        add("testo/documento", 0.9, "testo rilevato via OCR")
    if fr.get("white", 0) > 0.55 and stats.get("saturation", 1) < 0.18:
        add("documento o sfondo chiaro", 0.55 + fr["white"] * 0.3,
            "prevalenza di bianco a bassa saturazione")
    if fr.get("blue", 0) > 0.30:
        add("cielo o acqua", 0.45 + fr["blue"] * 0.5,
            "ampie aree blu sature")
    if fr.get("green", 0) > 0.30:
        add("vegetazione/natura", 0.45 + fr["green"] * 0.5,
            "ampie aree verdi sature")
    if fr.get("warm", 0) > 0.35 and stats.get("brightness", 1) < 0.65:
        add("luce calda/tramonto", 0.4 + fr["warm"] * 0.5,
            "toni caldi dominanti a luminosita' medio-bassa")
    if stats.get("brightness", 1) < 0.22 or fr.get("dark", 0) > 0.55:
        add("scena notturna o poco illuminata", 0.6,
            "luminosita' media molto bassa")
    if stats.get("brightness", 0) > 0.78:
        add("scena molto luminosa", 0.6, "luminosita' media alta")
    if stats.get("is_grayscale"):
        add("bianco e nero", 0.9, "saturazione quasi nulla")
    labels = {o["label"] for o in objects}
    if labels & {"car", "truck", "bus", "motorcycle", "bicycle", "train"}:
        add("strada/veicoli", 0.8, "veicoli rilevati dal detector")
    if labels & {"chair", "dining table", "couch", "bed", "tv", "laptop"}:
        add("interno", 0.7, "arredi/dispositivi rilevati dal detector")
    if "person" in labels:
        add("persone presenti (non identificate)", 0.8,
            "classe generica 'person' dal detector")
    tags.sort(key=lambda t: -t["confidence"])
    label = tags[0]["tag"] if tags else "scena generica"
    return {"label": label, "tags": tags[:6],
            "note": "euristica locale da colori/oggetti: indicativa, "
                    "non una classificazione certa"}


def analyze_image(source, *, ocr: bool = False, ocr_lang: str = "ita+eng",
                  ocr_engine=None, detector=None, face_detector=None,
                  use_yolo: bool = False, include_faces: bool = True,
                  limits: UploadLimits = DEFAULT_LIMITS) -> dict:
    """Analisi Lens completa di bytes o percorso immagine.

    ``detector``/``face_detector`` iniettabili ricevono i byte e
    restituiscono detection (vedi ``normalize_detections``). Senza
    Pillow: risultato header-only stdlib con ``available=False``.
    """
    data, filename = _read_source(source, limits)
    info = validate_upload(data, filename=filename, limits=limits)
    width, height = info["width"], info["height"]
    result = {
        "format": info["format"], "width": width, "height": height,
        "bytes": len(data), "megapixels": info["megapixels"],
        "aspect": round(width / height, 4) if height else None,
        "orientation": ("orizzontale" if width > height else
                        "verticale" if height > width else "quadrata"),
        "sha256": hashlib.sha256(data).hexdigest(),
        "available": False, "colors": [], "objects": [], "faces": [],
        "face_count": 0, "phash": None, "exif": {},
        "ocr": {"requested": bool(ocr), "available": False, "text": ""},
        "privacy": PRIVACY_NOTICE,
    }
    image = None
    try:
        from PIL import Image, ImageOps
    except ImportError:
        result["note"] = ("Pillow assente: fallback stdlib, solo formato "
                          "e dimensioni da header")
    else:
        try:
            with Image.open(io.BytesIO(data)) as opened:
                _check_dimensions(opened.width, opened.height, limits)
                result["exif"] = _safe_exif(opened)
                opened.load()
                image = ImageOps.exif_transpose(opened).copy()
        except LensError:
            raise
        except Exception as exc:
            raise LensError(f"immagine non decodificabile: {exc}",
                            code="decode_failed") from exc
    if image is not None:
        result["width"], result["height"] = image.width, image.height
        result["aspect"] = round(image.width / image.height, 4)
        result["orientation"] = (
            "orizzontale" if image.width > image.height else
            "verticale" if image.height > image.width else "quadrata")
        stats = _pixel_stats(image)
        result.update(stats)
        result["available"] = True
        result["colors"] = dominant_colors(image)
        result["phash"] = perceptual_hash(image)
    # Oggetti: detector iniettato > YOLO su richiesta > nessuno.
    objects, objects_source = [], "none"
    if detector is not None:
        try:
            objects = normalize_detections(detector(data))
            objects_source = "injected"
        except Exception as exc:
            result["objects_error"] = f"{type(exc).__name__}: {exc}"
    elif use_yolo:
        objects, objects_source = _yolo_objects(data), "yolov5"
    result["objects"] = objects
    result["objects_source"] = objects_source
    # Volti: SOLO presenza. Detector iniettato o Haar OpenCV.
    if include_faces:
        faces = None
        if face_detector is not None:
            try:
                faces = normalize_detections(face_detector(data),
                                             kind="face")
            except Exception as exc:
                result["faces_error"] = f"{type(exc).__name__}: {exc}"
                faces = []
        else:
            faces = _opencv_faces(data)
        result["faces"] = faces or []
        result["face_count"] = len(result["faces"])
        result["faces_checked"] = faces is not None
        if faces is None:
            result["faces_note"] = ("OpenCV assente: presenza volti non "
                                    "verificata (mai identificazione)")
    if ocr:
        result["ocr"] = {"requested": True,
                         **extract_text(data, lang=ocr_lang,
                                        ocr_engine=ocr_engine,
                                        limits=limits)}
    result["scene"] = _scene_heuristics(
        result, objects, result["ocr"].get("text", "")) \
        if image is not None else {
            "label": "sconosciuta (fallback header)", "tags": [],
            "note": "senza Pillow la scena non e' analizzabile"}
    result["summary"] = summary_text(result)
    result["search_queries"] = build_search_queries(result)
    return result


def summary_text(analysis: dict) -> str:
    """Descrizione italiana breve, solo da dati presenti nell'analisi."""
    parts = [f"Immagine {analysis.get('format', '?').upper()} "
             f"{analysis.get('width')}x{analysis.get('height')} "
             f"({analysis.get('orientation', '')})."]
    scene = (analysis.get("scene") or {}).get("label")
    if scene:
        parts.append(f"Scena probabile: {scene}.")
    colors = analysis.get("colors") or []
    if colors:
        parts.append("Colori dominanti: " + ", ".join(
            f"{c['name_it']} ({c['hex']}, {c['fraction']:.0%})"
            for c in colors[:3]) + ".")
    objects = analysis.get("objects") or []
    if objects:
        counts = Counter(o["label"] for o in objects)
        parts.append("Oggetti rilevati: " + ", ".join(
            f"{label} x{n}" if n > 1 else label
            for label, n in counts.most_common()) + ".")
    if analysis.get("face_count"):
        parts.append(f"Volti presenti: {analysis['face_count']} "
                     "(solo presenza, nessuna identificazione).")
    text = ((analysis.get("ocr") or {}).get("text") or "").strip()
    if text:
        parts.append(f"Testo letto: \"{text[:160]}\".")
    return " ".join(parts)


# ----------------------------------------------------------------------
# Query e ricerca per immagine
# ----------------------------------------------------------------------
_STOPWORDS = frozenset("""
il lo la i gli le un uno una di a da in con su per tra fra e o ma che
del della dei delle nel nella sul sulla al alla ai alle è sono come
the a an of to in on and or is are with for at by from this that it
""".split())


def _keywords(text: str, limit: int = 8) -> list[str]:
    words = re.findall(r"[A-Za-zÀ-ÿ0-9]{3,}", (text or "").lower())
    ranked = Counter(w for w in words if w not in _STOPWORDS)
    return [w for w, _ in ranked.most_common(limit)]


def build_search_queries(analysis: dict, max_queries: int = 6) -> list[dict]:
    """Query testuali da oggetti, OCR, scena e colori (deduplicate)."""
    queries, seen = [], set()

    def add(query: str, kind: str, reason: str):
        query = re.sub(r"\s+", " ", query).strip().lower()
        if len(query) >= 3 and query not in seen:
            seen.add(query)
            queries.append({"query": query, "kind": kind, "reason": reason})

    labels = [o["label"] for o in analysis.get("objects") or []
              if o["label"] != "face"]
    for label in dict.fromkeys(labels):
        add(label, "object", "oggetto rilevato nell'immagine")
    if len(set(labels)) > 1:
        add(" ".join(dict.fromkeys(labels))[:80], "objects",
            "combinazione di oggetti rilevati")
    ocr_words = _keywords((analysis.get("ocr") or {}).get("text", ""))
    if ocr_words:
        add(" ".join(ocr_words[:5]), "ocr", "parole chiave dal testo OCR")
    for tag in (analysis.get("scene") or {}).get("tags", [])[:2]:
        clean = re.sub(r"\(.*?\)", "", tag["tag"]).strip()
        if clean and "persone" not in clean:
            add(clean, "scene", tag.get("reason", "scena euristica"))
    colors = [c["name_en"] for c in (analysis.get("colors") or [])[:2]
              if c["name_en"] not in ("white", "black", "gray")]
    if colors and labels:
        add(f"{colors[0]} {labels[0]}", "color+object",
            "colore dominante + oggetto principale")
    elif colors:
        add(" ".join(colors) + " image", "color", "colori dominanti")
    return queries[:max(1, int(max_queries))]


def _candidate_field(candidate, *names, default=None):
    for name in names:
        value = candidate.get(name) if isinstance(candidate, dict) \
            else getattr(candidate, name, None)
        if value not in (None, ""):
            return value
    return default


def _rank_candidate(analysis: dict, candidate, queries: list[dict]) -> dict:
    title = str(_candidate_field(candidate, "title", "name",
                                 default="(senza titolo)"))
    url = str(_candidate_field(candidate, "url", "link", default=""))
    tags = _candidate_field(candidate, "tags", "keywords", default=[]) or []
    haystack = (title + " " + " ".join(str(t) for t in tags)).lower()
    query_words = set()
    for q in queries:
        query_words.update(_keywords(q["query"], limit=12))
    components = {}
    if query_words:
        components["text"] = round(
            sum(1 for w in query_words if w in haystack)
            / len(query_words), 4)
    labels = {o["label"] for o in analysis.get("objects") or []}
    if labels:
        components["objects"] = round(
            sum(1 for label in labels if label in haystack)
            / len(labels), 4)
    cand_colors = _candidate_field(candidate, "colors",
                                   "dominant_colors", default=None)
    if cand_colors and analysis.get("colors"):
        normalized = []
        for c in cand_colors:
            if isinstance(c, dict) and c.get("rgb"):
                normalized.append(c)
            elif isinstance(c, dict) and c.get("hex"):
                hx = c["hex"].lstrip("#")
                if len(hx) == 6:
                    normalized.append({
                        "rgb": [int(hx[i:i + 2], 16) for i in (0, 2, 4)],
                        "fraction": c.get("fraction", 0.1)})
        dist = _palette_distance(analysis["colors"], normalized)
        if dist is not None:
            components["colors"] = round(max(0.0, 1.0 - dist / 220.0), 4)
    # Similarita' hash: da phash fornito o dai byte del candidato.
    cand_hash = _candidate_field(candidate, "phash", "dhash", default=None)
    if isinstance(cand_hash, dict):
        cand_hash = cand_hash.get("dhash")
    cand_bytes = _candidate_field(candidate, "data", "bytes",
                                  "thumbnail_bytes", default=None)
    if not cand_hash and isinstance(cand_bytes, (bytes, bytearray)):
        try:
            cand = analyze_image(bytes(cand_bytes), include_faces=False)
            cand_hash = (cand.get("phash") or {}).get("dhash")
        except LensError:
            cand_hash = None
    own_hash = (analysis.get("phash") or {}).get("dhash")
    hash_distance = None
    if own_hash and cand_hash:
        similarity = hash_similarity(own_hash, str(cand_hash))
        if similarity is not None:
            components["hash"] = similarity
            hash_distance = hamming_distance(own_hash, str(cand_hash))
    weights = {"hash": 0.45, "text": 0.25, "objects": 0.20, "colors": 0.10}
    active = {k: weights[k] for k in components}
    score = (sum(components[k] * w for k, w in active.items())
             / sum(active.values())) if active else 0.0
    return {"title": title, "url": url,
            "source": str(_candidate_field(candidate, "source",
                                           default="")),
            "score": round(score, 4), "components": components,
            "hash_distance": hash_distance,
            "near_duplicate": bool(hash_distance is not None
                                   and hash_distance <= 6)}


def search_by_image(source, *, candidates=None, search_fn=None,
                    limit: int = 20, analysis: dict | None = None,
                    **analyze_kwargs) -> dict:
    """Ricerca per immagine: query derivate + ranking dei candidati.

    Sorgenti candidati, in ordine: ``candidates`` forniti dal
    chiamante; ``search_fn(query) -> iterable`` iniettabile (test
    offline); altrimenti i provider immagini liberi di VTool
    (``vtool.images.search_images``, rete) sulle prime query.
    """
    if analysis is None:
        analysis = source if isinstance(source, dict) \
            else analyze_image(source, **analyze_kwargs)
    queries = analysis.get("search_queries") or build_search_queries(analysis)
    pool, errors = [], {}
    if candidates is not None:
        pool = list(candidates)
    elif search_fn is not None:
        for q in queries[:3]:
            try:
                pool.extend(search_fn(q["query"]) or [])
            except Exception as exc:
                errors[q["query"]] = f"{type(exc).__name__}: {exc}"
    else:
        from .images import search_images  # provider liberi esistenti
        for q in queries[:3]:
            found, errs = search_images(q["query"], limit=limit)
            pool.extend(found)
            errors.update(errs)
    ranked, seen = [], set()
    for candidate in pool:
        entry = _rank_candidate(analysis, candidate, queries)
        key = entry["url"].rstrip("/").lower() or entry["title"].lower()
        if key in seen:
            continue
        seen.add(key)
        ranked.append(entry)
    ranked.sort(key=lambda e: -e["score"])
    return {"queries": queries, "results": ranked[:max(1, int(limit))],
            "errors": errors, "privacy": PRIVACY_NOTICE,
            "note": "ranking locale: hash percettivo + testo/oggetti/"
                    "colori; nessuna immagine inviata a servizi esterni"}


def compare_images(source_a, source_b, **kwargs) -> dict:
    """Confronto due immagini: hash, colori, verdetto duplicato."""
    a = source_a if isinstance(source_a, dict) \
        else analyze_image(source_a, include_faces=False, **kwargs)
    b = source_b if isinstance(source_b, dict) \
        else analyze_image(source_b, include_faces=False, **kwargs)
    ha, hb = a.get("phash") or {}, b.get("phash") or {}
    d_dist = hamming_distance(ha.get("dhash", ""), hb.get("dhash", ""))
    a_dist = hamming_distance(ha.get("ahash", ""), hb.get("ahash", ""))
    palette = _palette_distance(a.get("colors") or [], b.get("colors") or [])
    if d_dist is None:
        verdict = "confronto hash non disponibile (fallback header)"
    elif d_dist == 0 and a.get("sha256") == b.get("sha256"):
        verdict = "file identico"
    elif d_dist <= 6:
        verdict = ("quasi-duplicato (stessa immagine, possibile "
                   "resize/compressione)")
    elif d_dist <= 14:
        verdict = "molto simile"
    elif d_dist <= 24:
        verdict = "qualche somiglianza"
    else:
        verdict = "immagini diverse"
    return {"dhash_distance": d_dist, "ahash_distance": a_dist,
            "hash_similarity": hash_similarity(ha.get("dhash", ""),
                                               hb.get("dhash", "")),
            "palette_distance": palette,
            "same_file": bool(a.get("sha256")
                              and a.get("sha256") == b.get("sha256")),
            "verdict": verdict}


# ----------------------------------------------------------------------
# Chatbot sull'immagine (deterministico, solo dati dell'analisi)
# ----------------------------------------------------------------------
def _box_position(box) -> str:
    if not box:
        return "posizione non disponibile"
    cx, cy = box["x"] + box["w"] / 2, box["y"] + box["h"] / 2
    horiz = "sinistra" if cx < 0.38 else "destra" if cx > 0.62 else "centro"
    vert = "in alto" if cy < 0.38 else "in basso" if cy > 0.62 else "al centro"
    return f"{vert} a {horiz}" if horiz != "centro" else vert


def chat_about_image(analysis: dict, question: str,
                     history: list | None = None) -> dict:
    """Risponde a una domanda sull'immagine usando solo l'analisi.

    Intent IT/EN: descrizione, colori, testo, oggetti (conteggio e
    posizione), persone/volti (mai identificazione), scena, qualita',
    dimensioni/formato, EXIF, hash/duplicati, ricerca simili, privacy.
    """
    q = re.sub(r"\s+", " ", (question or "").lower()).strip()
    suggestions = ["Descrivi l'immagine", "Che colori ci sono?",
                   "Che testo c'è scritto?", "Cerca immagini simili"]
    if not q:
        return {"answer": "Fammi una domanda sull'immagine: " +
                "; ".join(suggestions) + ".", "intent": "help",
                "evidence": {}, "suggestions": suggestions}

    def reply(answer, intent, evidence=None):
        return {"answer": answer, "intent": intent,
                "evidence": evidence or {}, "suggestions": suggestions}

    colors = analysis.get("colors") or []
    objects = analysis.get("objects") or []
    ocr = analysis.get("ocr") or {}

    if re.search(r"chi (è|e')|identifica|nome della persona|who is|"
                 r"recognize|riconosci", q):
        return reply(
            "Non identifico le persone: per privacy non faccio "
            "riconoscimento facciale. Posso solo dirti se ci sono "
            f"volti presenti: {analysis.get('face_count', 0)} rilevati "
            "(presenza generica, senza identità).", "privacy_identity",
            {"face_count": analysis.get("face_count", 0)})
    if re.search(r"privacy|sicurezz|dati personali|gps|dove è stata "
                 r"scattata|geolocal", q):
        return reply(PRIVACY_NOTICE + " L'analisi è locale e le "
                     "coordinate GPS EXIF vengono sempre escluse.",
                     "privacy")
    if re.search(r"colore|colori|color|palette", q):
        if not colors:
            return reply("Colori non analizzabili (fallback senza "
                         "Pillow).", "colors")
        return reply("Colori dominanti: " + ", ".join(
            f"{c['name_it']} {c['hex']} ({c['fraction']:.0%})"
            for c in colors) + ".", "colors", {"colors": colors})
    if re.search(r"testo|scritto|leggi|ocr|text|read", q):
        if ocr.get("text"):
            return reply(f"Testo letto via OCR: \"{ocr['text'][:500]}\"",
                         "ocr", {"text": ocr["text"]})
        if not ocr.get("requested"):
            return reply("L'OCR non è stato eseguito su questa "
                         "immagine: ri-analizzala con ocr=True per "
                         "leggere il testo (pytesseract opzionale).",
                         "ocr")
        return reply("Nessun testo rilevato dall'OCR"
                     + (f" ({ocr['note']})." if ocr.get("note") else "."),
                     "ocr")
    if re.search(r"quante persone|quanti volti|persone|volti|face|people", q):
        if not analysis.get("faces_checked", True):
            return reply("Presenza volti non verificata: OpenCV non è "
                         "disponibile. In ogni caso non identificherei "
                         "nessuno, solo conteggio di presenza.",
                         "faces")
        n = analysis.get("face_count", 0)
        people = sum(1 for o in objects if o["label"] == "person")
        extra = f" Il detector segnala anche {people} classe/i " \
                "'person' generica/he." if people else ""
        return reply(f"Volti presenti: {n} (solo presenza, nessuna "
                     f"identificazione).{extra}", "faces",
                     {"face_count": n})
    if re.search(r"oggett|cosa c'è(?!\s+in\s)|cosa si vede|object|"
                 r"what is in|quanti|dove si trova|posizione", q):
        if not objects:
            src = analysis.get("objects_source", "none")
            return reply(
                "Nessun oggetto rilevato"
                + (" (nessun detector attivo: usa detector=... o "
                   "use_yolo=True)." if src == "none" else "."),
                "objects")
        counts = Counter(o["label"] for o in objects)
        lines = []
        for label, n in counts.most_common():
            first = next(o for o in objects if o["label"] == label)
            conf = (f", confidenza {first['confidence']:.0%}"
                    if first.get("confidence") is not None else "")
            lines.append(f"{label} x{n} ({_box_position(first.get('box'))}"
                         f"{conf})")
        return reply("Oggetti rilevati: " + "; ".join(lines) + ".",
                     "objects", {"objects": objects})
    if re.search(r"scena|ambiente|interno|esterno|paesaggio|scene|"
                 r"dove siamo", q):
        scene = analysis.get("scene") or {}
        tags = scene.get("tags") or []
        detail = "; ".join(f"{t['tag']} ({t['confidence']:.0%}: "
                           f"{t['reason']})" for t in tags)
        return reply(f"Scena probabile: {scene.get('label', 'generica')}."
                     + (f" Indizi: {detail}." if detail else "")
                     + " È un'euristica locale, non una certezza.",
                     "scene", {"scene": scene})
    if re.search(r"qualit|nitid|sfocat|risoluzion|luminos|quality|sharp", q):
        if not analysis.get("available"):
            return reply("Qualità non analizzabile senza Pillow.",
                         "quality")
        sharp = analysis.get("sharpness", 0)
        verdict = ("nitida" if sharp >= 12 else "discreta"
                   if sharp >= 5 else "morbida/sfocata")
        return reply(
            f"Immagine {verdict}: nitidezza (gradiente medio) {sharp}, "
            f"luminosità {analysis.get('brightness', 0):.0%}, contrasto "
            f"{analysis.get('contrast', 0):.0%}, saturazione "
            f"{analysis.get('saturation', 0):.0%}, "
            f"{analysis.get('megapixels')} MP.", "quality")
    if re.search(r"dimension|formato|grande|pixel|size|format|peso", q):
        return reply(
            f"{str(analysis.get('format', '?')).upper()} "
            f"{analysis.get('width')}x{analysis.get('height')} px "
            f"({analysis.get('orientation')}, "
            f"{analysis.get('megapixels')} MP, "
            f"{analysis.get('bytes')} byte).", "dimensions")
    if re.search(r"exif|fotocamera|quando|data di scatto|camera|when", q):
        exif = analysis.get("exif") or {}
        known = {k: v for k, v in exif.items() if k != "gps_excluded"}
        if not known:
            return reply("Nessun dato EXIF utile presente (le "
                         "coordinate GPS vengono comunque sempre "
                         "escluse).", "exif")
        return reply("EXIF: " + ", ".join(f"{k}={v}" for k, v in
                                          known.items()) +
                     ". GPS escluso per privacy.", "exif", {"exif": known})
    if re.search(r"hash|duplicat|impronta|fingerprint", q):
        phash = analysis.get("phash") or {}
        if not phash:
            return reply("Hash percettivo non disponibile (fallback "
                         "senza Pillow).", "hash")
        return reply(f"dHash {phash['dhash']}, aHash {phash['ahash']} "
                     f"(64 bit): immagini con distanza di Hamming "
                     f"≤6 sono quasi-duplicati. SHA-256 file: "
                     f"{str(analysis.get('sha256', ''))[:16]}…", "hash",
                     {"phash": phash})
    if re.search(r"cerca|simili|search|similar|query|trova", q):
        queries = analysis.get("search_queries") or \
            build_search_queries(analysis)
        if not queries:
            return reply("Non ho abbastanza elementi (oggetti/testo/"
                         "scena) per costruire query di ricerca.",
                         "search")
        return reply("Query di ricerca derivate dall'immagine: " +
                     "; ".join(f"\"{x['query']}\" ({x['kind']})"
                               for x in queries) +
                     ". Posso usarle con search_by_image() e "
                     "riordinare i candidati per similarità di hash.",
                     "search", {"queries": queries})
    if re.search(r"alto a sinistra|alto a destra|basso a sinistra|"
                 r"basso a destra|angolo|corner", q):
        grid = analysis.get("grid_3x3") or []
        if not grid:
            return reply("Griglia colori non disponibile.", "position")
        pos = {"alto a sinistra": (0, 0), "alto a destra": (0, 2),
               "basso a sinistra": (2, 0), "basso a destra": (2, 2)}
        for name, (gy, gx) in pos.items():
            if name in q:
                cell = grid[gy][gx]
                return reply(f"In {name} domina il {cell['name_it']} "
                             f"({cell['hex']}).", "position",
                             {"cell": cell})
    if re.search(r"descrivi|descrizione|riassumi|describe|summary|"
                 r"che immagine", q):
        return reply(analysis.get("summary") or summary_text(analysis),
                     "describe")
    return reply("Non ho un dato certo per rispondere a questo. "
                 + (analysis.get("summary") or summary_text(analysis))
                 + " Prova a chiedermi: " + "; ".join(suggestions) + ".",
                 "fallback")


class LensSession:
    """Sessione Lens su una immagine: analisi una volta, poi chat/ricerca."""

    def __init__(self, source, **analyze_kwargs):
        self.analysis = analyze_image(source, **analyze_kwargs)
        self.history: list[dict] = []

    def ask(self, question: str) -> dict:
        """Domanda in linguaggio naturale sull'immagine."""
        result = chat_about_image(self.analysis, question, self.history)
        self.history.append({"question": question, **result})
        return result

    def search(self, candidates=None, search_fn=None, limit: int = 20):
        """Ricerca per immagine riusando l'analisi gia' calcolata."""
        return search_by_image(None, candidates=candidates,
                               search_fn=search_fn, limit=limit,
                               analysis=self.analysis)

    def compare(self, other) -> dict:
        """Confronto hash/colori con un'altra immagine o analisi."""
        return compare_images(self.analysis, other)


__all__ = [
    "DEFAULT_LIMITS", "PRIVACY_NOTICE", "SUPPORTED_FORMATS", "LensError",
    "LensSession", "UploadLimits", "analyze_image", "available",
    "build_search_queries", "chat_about_image", "color_name",
    "compare_images", "dominant_colors", "extract_text",
    "hamming_distance", "hash_similarity", "header_dimensions",
    "normalize_detections", "perceptual_hash", "search_by_image",
    "sniff_format", "summary_text", "validate_upload",
]
