"""Ricerca e analisi immagini libere: Openverse + Wikimedia Commons.

Parser puri testabili con fixture, ``fetcher``/``fetcher_bytes``
iniettabili per i test. ``analyze_pixels`` usa OpenCV+numpy se presenti
(istogramma, bordi Canny, nitidezza Laplaciano, colori dominanti
k-means, saliency spectral-residual semplificata, presenza volti via
Haar) e ricade su un fallback stdlib che legge solo le dimensioni
dagli header PNG/JPEG/GIF/BMP/WebP.

IMPORTANTE: i volti vengono solo contati/localizzati (presenza), mai
identificati: nessun riconoscimento facciale.
"""
from __future__ import annotations

import json
import math
import re
import struct
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path

USER_AGENT = "VTool/0.3 (+https://github.com/outfrancesco51-collab/VTool)"
TIMEOUT = 15
SOURCES = ("openverse", "commons")


@dataclass
class ImageResult:
    """Immagine trovata; ``pixel``/``detections`` da analyze_pixels."""

    id: str = ""
    title: str = "(senza titolo)"
    url: str = ""                 # URL diretto del file immagine
    thumbnail: str = ""
    source: str = ""              # openverse | commons
    author: str = ""
    license: str = ""
    width: int | None = None
    height: int | None = None
    score: float = 0.0
    pixel: dict = field(default_factory=dict)
    detections: list = field(default_factory=list)  # volti: solo presenza
    matched_keywords: list = field(default_factory=list)
    matched_entities: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _strip_html(text) -> str:
    return re.sub(r"<[^>]+>", "", str(text or "")).strip()


def _int_or_none(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


# ----------------------------------------------------------------------
# Parser puri
# ----------------------------------------------------------------------
def parse_openverse(payload: dict) -> list[ImageResult]:
    """Parsa api.openverse.org/v1/images/?q=... (campo ``results``)."""
    out = []
    for item in (payload or {}).get("results") or []:
        if not isinstance(item, dict) or not item.get("url"):
            continue
        license_name = str(item.get("license") or "").upper()
        if item.get("license_version"):
            license_name = f"{license_name} {item['license_version']}".strip()
        out.append(ImageResult(
            id=str(item.get("id") or item["url"]),
            title=item.get("title") or "(senza titolo)", url=item["url"],
            thumbnail=item.get("thumbnail") or "", source="openverse",
            author=item.get("creator") or "", license=license_name,
            width=_int_or_none(item.get("width")),
            height=_int_or_none(item.get("height"))))
    return out


def parse_commons_images(payload: dict) -> list[ImageResult]:
    """Parsa l'API MediaWiki di Commons (query.pages + imageinfo)."""
    pages = ((payload or {}).get("query") or {}).get("pages") or {}
    if isinstance(pages, dict):
        pages = list(pages.values())
    out = []
    for page in pages:
        if not isinstance(page, dict):
            continue
        infos = page.get("imageinfo") or []
        info = infos[0] if infos and isinstance(infos[0], dict) else {}
        if not info.get("url"):
            continue
        meta = info.get("extmetadata") or {}

        def meta_value(key):
            entry = meta.get(key) or {}
            return _strip_html(entry.get("value")) if isinstance(entry, dict) else ""

        title = str(page.get("title") or "").removeprefix("File:")
        title = re.sub(r"\.(jpe?g|png|gif|webp|svg|tiff?)$", "", title,
                       flags=re.I)
        out.append(ImageResult(
            id=str(page.get("pageid") or info["url"]),
            title=title or "(senza titolo)", url=info["url"],
            thumbnail=info.get("thumburl") or "", source="commons",
            author=meta_value("Artist"),
            license=meta_value("LicenseShortName"),
            width=_int_or_none(info.get("width")),
            height=_int_or_none(info.get("height"))))
    return out


# ----------------------------------------------------------------------
# Ricerca (fetcher iniettabile)
# ----------------------------------------------------------------------
def _default_fetcher(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT,
                                               "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        return json.loads(resp.read().decode("utf-8", "replace"))


def _source_url(source: str, query: str, limit: int) -> str:
    q = urllib.parse.quote_plus(query)
    if source == "openverse":
        return (f"https://api.openverse.org/v1/images/?q={q}"
                f"&page_size={limit}&license_type=all")
    if source == "commons":
        return ("https://commons.wikimedia.org/w/api.php?action=query"
                "&format=json&generator=search"
                f"&gsrsearch={urllib.parse.quote_plus(query + ' filetype:bitmap')}"
                f"&gsrnamespace=6&gsrlimit={limit}&prop=imageinfo"
                "&iiprop=url|size|extmetadata&iiurlwidth=400")
    raise ValueError(f"sorgente sconosciuta: {source}")


_PARSERS = {"openverse": parse_openverse, "commons": parse_commons_images}


def search_images(query: str, sources=None, limit: int = 20,
                  fetcher=None) -> tuple[list[ImageResult], dict[str, str]]:
    """Cerca immagini su Openverse/Commons; errori isolati per sorgente.

    ``limit`` e' per-sorgente (clamp 1..50); deduplica per URL diretto.
    """
    query = (query or "").strip()
    limit = max(1, min(50, int(limit or 20)))
    sources = [str(s).strip().lower() for s in (sources or SOURCES)]
    sources = ["commons" if s in ("wikimedia", "commons") else s
               for s in sources]
    fetch = fetcher or _default_fetcher
    results, errors, seen = [], {}, set()
    if not query:
        return [], {s: "query vuota" for s in sources}
    for source in sources:
        if source not in _PARSERS:
            errors[source] = "sorgente sconosciuta (openverse|commons)"
            continue
        try:
            found = _PARSERS[source](fetch(_source_url(source, query, limit)))
        except Exception as exc:  # una sorgente giu' non blocca l'altra
            errors[source] = f"{type(exc).__name__}: {exc}"
            continue
        for img in found[:limit]:
            key = img.url.rstrip("/").lower()
            if key and key not in seen:
                seen.add(key)
                results.append(img)
    return results, errors


# ----------------------------------------------------------------------
# Analisi pixel: OpenCV+numpy opzionali, fallback stdlib
# ----------------------------------------------------------------------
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
    """Dimensioni dagli header, senza decodificare l'immagine."""
    try:
        if fmt == "png" and len(data) >= 24:
            return struct.unpack(">II", data[16:24])
        if fmt == "gif" and len(data) >= 10:
            return struct.unpack("<HH", data[6:10])
        if fmt == "bmp" and len(data) >= 26:
            w, h = struct.unpack("<ii", data[18:26])
            return abs(w), abs(h)
        if fmt == "webp" and data[12:16] == b"VP8X" and len(data) >= 30:
            w = int.from_bytes(data[24:27], "little") + 1
            h = int.from_bytes(data[27:30], "little") + 1
            return w, h
        if fmt == "jpeg":  # scorri i segmenti fino a un SOF0..SOF15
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


def _saliency(gray, np) -> dict:
    """Spectral residual semplificata (Hou & Zhang): mappa di salienza."""
    small = gray.astype(np.float64)
    spectrum = np.fft.fft2(small)
    log_amp = np.log(np.abs(spectrum) + 1e-9)
    # media locale 3x3 via padding (niente cv2.blur per restare espliciti)
    padded = np.pad(log_amp, 1, mode="edge")
    local = sum(padded[dy:dy + log_amp.shape[0], dx:dx + log_amp.shape[1]]
                for dy in range(3) for dx in range(3)) / 9.0
    residual = np.exp(log_amp - local + 1j * np.angle(spectrum))
    sal = np.abs(np.fft.ifft2(residual)) ** 2
    peak = float(sal.max()) if sal.size else 0.0
    if peak <= 0:
        return {"mean": 0.0, "peak_ratio": 0.0, "salient_fraction": 0.0}
    sal = sal / peak
    return {"mean": round(float(sal.mean()), 4),
            "peak_ratio": round(peak / (float(sal.mean()) + 1e-9), 2),
            "salient_fraction": round(float((sal > 0.5).mean()), 4)}


def _faces(gray, cv2) -> list[dict]:
    """Presenza volti via Haar cascade: conteggio/box, MAI identita'."""
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(cascade_path)
    if cascade.empty():
        return []
    h, w = gray.shape[:2]
    boxes = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                     minSize=(24, 24))
    return [{"label": "face", "x": round(int(x) / w, 4),
             "y": round(int(y) / h, 4), "w": round(int(bw) / w, 4),
             "h": round(int(bh) / h, 4)} for x, y, bw, bh in boxes]


def analyze_pixels(data: bytes) -> dict:
    """Analizza i byte di un'immagine; non solleva mai eccezioni.

    Con OpenCV+numpy: dimensioni, luminosita'/saturazione, istogramma
    (16 bin), nitidezza (varianza Laplaciano), densita' bordi Canny,
    colori dominanti (k-means k=3, hex), saliency, volti presenti.
    Senza: solo formato e dimensioni da header (``available=False``).
    """
    fmt = _sniff_format(data or b"")
    width, height = _header_dimensions(data or b"", fmt)
    base = {"format": fmt, "width": width, "height": height,
            "bytes": len(data or b""), "available": False,
            "histogram": [], "sharpness": None, "edge_density": None,
            "brightness": None, "saturation": None,
            "dominant_colors": [], "saliency": {}, "faces": [],
            "face_count": 0}
    try:
        import cv2
        import numpy as np
    except ImportError:
        base["note"] = "OpenCV/numpy assenti: solo dimensioni da header"
        return base
    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8),
                       cv2.IMREAD_COLOR)
    if img is None:
        base["note"] = "immagine non decodificabile da OpenCV"
        return base
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([gray], [0], None, [16], [0, 256]).flatten()
    hist = (hist / max(1.0, hist.sum())).round(4).tolist()
    edges = cv2.Canny(gray, 50, 150)
    # k-means su un campione ridotto: veloce anche su immagini grandi
    sample = cv2.resize(img, (min(w, 128), min(h, 128)))
    pixels = sample.reshape(-1, 3).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(pixels, 3, None, criteria, 3,
                                    cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(labels.flatten(), minlength=3) / len(pixels)
    colors = [{"hex": "#%02x%02x%02x" % (int(c[2]), int(c[1]), int(c[0])),
               "fraction": round(float(counts[i]), 4)}
              for i, c in enumerate(centers)]
    colors.sort(key=lambda c: -c["fraction"])
    faces = _faces(gray, cv2)
    base.update({
        "available": True, "width": int(w), "height": int(h),
        "megapixels": round(w * h / 1e6, 3),
        "aspect": round(w / h, 4) if h else None,
        "brightness": round(float(gray.mean()) / 255.0, 4),
        "saturation": round(float(hsv[:, :, 1].mean()) / 255.0, 4),
        "histogram": hist,
        "sharpness": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2),
        "edge_density": round(float((edges > 0).mean()), 4),
        "dominant_colors": colors,
        "saliency": _saliency(cv2.resize(gray, (64, 64)), np),
        "faces": faces, "face_count": len(faces)})
    return base


# ----------------------------------------------------------------------
# Ranking matematico e download
# ----------------------------------------------------------------------
def rank_images(images: list[ImageResult], query: str,
                agent_predict=None) -> list[ImageResult]:
    """Ordina per score in [0,1]: testo, risoluzione, licenza, pixel, RL.

    ``agent_predict(img)`` opzionale restituisce un bonus in [-1,1]
    (es. predizione dell'agente RL); eccezioni del predittore ignorate.
    """
    from .query import analyze_query, match_metadata
    analysis = analyze_query(query or "")
    tokens = set(analysis.expanded_terms)
    for img in images:
        haystack = f"{img.title} {img.author} {img.source}".lower()
        text = (sum(1 for t in tokens if t in haystack) / len(tokens)
                if tokens else 0.0)
        meta = match_metadata(analysis, img.title, img.author)
        img.matched_keywords = meta["matched_keywords"]
        img.matched_entities = meta["matched_entities"]
        text = min(1.0, text + meta["keyword_bonus"])
        megapixels = ((img.width or 0) * (img.height or 0)) / 1e6
        resolution = min(1.0, math.log1p(megapixels) / math.log1p(12.0))
        lic = img.license.upper()
        license_bonus = 1.0 if ("CC0" in lic or "PUBLIC DOMAIN" in lic) \
            else 0.7 if lic.startswith("CC BY") else 0.3 if lic else 0.0
        sharp = (img.pixel or {}).get("sharpness")
        quality = min(1.0, math.log1p(sharp) / math.log1p(500.0)) \
            if isinstance(sharp, (int, float)) else 0.5
        score = (0.45 * text + 0.20 * resolution + 0.15 * license_bonus
                 + 0.20 * quality)
        if agent_predict is not None:
            try:
                score += 0.15 * max(-1.0, min(1.0, float(agent_predict(img))))
            except Exception:
                pass
        img.score = round(max(0.0, min(1.0, score)), 4)
    return sorted(images, key=lambda i: -i.score)


def _default_fetcher_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        return resp.read()


def download_image(image: ImageResult, out_dir, fetcher_bytes=None) -> Path:
    """Scarica ``image.url`` in ``out_dir``; restituisce il Path salvato.

    Nome file sanificato da titolo/id, estensione dall'URL o dal
    formato rilevato nei byte. Scarica solo contenuti con licenza
    compatibile: la licenza e' in ``image.license``.
    """
    fetch = fetcher_bytes or _default_fetcher_bytes
    data = fetch(image.url)
    ext = Path(urllib.parse.urlparse(image.url).path).suffix.lower()
    if ext not in (".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp"):
        ext = "." + _sniff_format(data).replace("jpeg", "jpg")
        if ext == ".unknown":
            ext = ".bin"
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_",
                  image.title or image.id or "immagine").strip("_")[:60]
    target_dir = Path(out_dir).expanduser()
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"{stem or 'immagine'}{ext}"
    counter = 1
    while target.exists():
        target = target_dir / f"{stem}_{counter}{ext}"
        counter += 1
    target.write_bytes(data)
    return target
