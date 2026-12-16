"""Upscale/enhance runtime di immagini e frame piccoli o grezzi.

Scopo pratico: dare a ``vtool.lens`` / ``vtool.frame_search`` (e
all'occhio) un'immagine piu' grande e leggibile prima dell'analisi —
OCR, detector e hash lavorano meglio su frame non minuscoli, poco
contrastati o rumorosi. Pipeline, in ordine:

1. **Denoise** alla risoluzione nativa (prima che l'upscale amplifichi
   il rumore): ``fastNlMeans`` con OpenCV, mediana con blend in PIL.
2. **Contrasto**: CLAHE sul canale L (LAB) con OpenCV; in PIL CLAHE
   non esiste, quindi viene approssimato con autocontrast con blend
   e il report lo dichiara.
3. **Upscale**: OpenCV ``dnn_superres`` *solo* se un modello locale
   e' presente (parametro ``model_path`` o env
   ``VTOOL_SUPERRES_MODEL``; mai download automatici), altrimenti
   ``INTER_LANCZOS4``/``INTER_CUBIC``; fallback PIL
   ``Resampling.LANCZOS``/``BICUBIC``.
4. **Sharpen unsharp** alla risoluzione di uscita: maschera
   gaussiana sottratta con peso (OpenCV ``addWeighted``, PIL
   ``UnsharpMask``).

ONESTA' — NESSUN DETTAGLIO CREATO
---------------------------------
L'enhance **non crea dettaglio reale** e non "recupera" informazione
assente: interpola pixel esistenti, sopprime parte del rumore,
ridistribuisce il contrasto e accentua i bordi gia' presenti. Un
testo illeggibile a 80px resta illeggibile a 320px, solo piu' grande;
lo sharpen puo' introdurre aloni e il denoise puo' cancellare
texture fine. Anche un modello ``dnn_superres`` *stima* pixel
plausibili appresi da altri dati: puo' inventare texture che
nell'originale non c'erano. Per questo il report dichiara motore,
passi applicati/saltati e metriche prima/dopo, e l'originale va
conservato per qualsiasi verifica.

Metriche prima/dopo: dimensioni, luminosita', contrasto (deviazione
standard del grigio), range dinamico (p95-p5), nitidezza (varianza
del Laplaciano calcolata in stdlib su campione ridotto, senza
clipping), gradiente medio, proxy di rumore (MAD del Laplaciano),
saturazione, entropia. Attenzione: la nitidezza a risoluzione
diversa non e' direttamente confrontabile (l'upscale la abbassa per
costruzione), quindi il report include anche metriche *comparabili*:
l'uscita riportata alle dimensioni originali, confrontata con
l'originale — il delta onesto e' quello.

Dipendenze: stdlib + Pillow (decode/metriche/encode PNG). OpenCV e'
opzionale e importato lazy solo quando serve: se presente accelera
denoise/CLAHE/upscale/sharpen, se assente si usa il fallback PIL e
il report lo dice. Nessuna rete, nessun download di modelli.

Integrazione con lens/frame_search (enhance *prima* dell'analisi)::

    from vtool import enhance, lens, frame_search
    result = enhance.enhance_image(frame_bytes, scale=2)
    analysis = lens.analyze_image(result.png_bytes, ocr=True)
    # oppure in un colpo solo:
    out = enhance.enhance_before_lens(frame_bytes, ocr=True)
    out = enhance.enhance_before_frame_search(frame_bytes)
    png, report = enhance.prepare_for_analysis(frame_bytes)
"""
from __future__ import annotations

import importlib.util
import io
import math
import os
import re
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

__all__ = [
    "HONESTY_NOTICE", "MODEL_ENV_VAR", "EnhanceError", "EnhanceOptions",
    "EnhanceResult", "available", "superres_model_info", "image_metrics",
    "needs_enhancement", "enhance_image", "enhance_bytes",
    "prepare_for_analysis", "enhance_before_lens",
    "enhance_before_frame_search",
]

HONESTY_NOTICE = (
    "Enhance non crea dettaglio reale: interpola i pixel esistenti, "
    "riduce parte del rumore, ridistribuisce il contrasto e accentua "
    "i bordi gia' presenti. Anche dnn_superres stima pixel plausibili "
    "e puo' inventare texture assenti nell'originale. Conserva "
    "l'originale per ogni verifica.")

MODEL_ENV_VAR = "VTOOL_SUPERRES_MODEL"
# Modelli noti di cv2.dnn_superres: nome file -> (nome setModel, scale).
_SUPERRES_MODELS = ("edsr", "espcn", "fsrcnn", "lapsrn")
_INTERPOLATIONS = ("lanczos", "cubic")


class EnhanceError(ValueError):
    """Errore di validazione/decodifica con codice macchina ``code``."""

    def __init__(self, message: str, code: str = "invalid_image"):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class EnhanceOptions:
    """Parametri della pipeline; i default sono prudenti e dichiarati.

    ``scale`` (1..4, oltre viene cappato con warning) oppure
    ``target_width``/``target_height`` (uno solo = aspetto conservato)
    oppure ``target_min_dimension`` (scala quanto basta a raggiungerla).
    Le forze sono in [0,1] (``sharpen_amount`` in [0,2]); 0 disattiva
    il passo. Con ``auto=True`` i passi vengono applicati solo se le
    metriche dell'originale li giustificano (rumore alto, contrasto
    basso, nitidezza bassa) e il report spiega ogni scelta; con
    ``auto=False`` vengono applicati come richiesti.
    """

    scale: float = 2.0
    target_width: int | None = None
    target_height: int | None = None
    target_min_dimension: int | None = None
    interpolation: str = "lanczos"        # lanczos | cubic
    denoise_strength: float = 0.5
    sharpen_amount: float = 0.6
    sharpen_radius: float = 1.6
    contrast_strength: float = 0.5
    clahe: bool = True
    clahe_clip_limit: float = 2.0
    auto: bool = True
    prefer_opencv: bool = True
    model_path: str | None = None
    strict_model: bool = False
    max_bytes: int = 10 * 1024 * 1024
    max_pixels: int = 40_000_000
    max_output_dimension: int = 4096
    max_output_pixels: int = 16_000_000


@dataclass(frozen=True)
class EnhanceResult:
    """PNG migliorato + report JSON-serializzabile (unpackabile)."""

    png_bytes: bytes
    report: dict = field(default_factory=dict)

    @property
    def data(self) -> bytes:
        return self.png_bytes

    @property
    def width(self) -> int | None:
        return (self.report.get("output") or {}).get("width")

    @property
    def height(self) -> int | None:
        return (self.report.get("output") or {}).get("height")

    def __iter__(self):
        yield self.png_bytes
        yield self.report

    def to_dict(self, include_bytes: bool = False) -> dict:
        out = {"format": "png", "bytes": len(self.png_bytes),
               "report": self.report}
        if include_bytes:
            out["png_bytes"] = self.png_bytes
        return out


def available() -> dict:
    """Stato dipendenze senza importare OpenCV (solo find_spec)."""
    model = os.environ.get(MODEL_ENV_VAR, "").strip()
    return {
        "pil": importlib.util.find_spec("PIL") is not None,
        "opencv": importlib.util.find_spec("cv2") is not None,
        # dnn_superres si verifica lazy all'uso: qui non importiamo cv2.
        "opencv_dnn_superres": None,
        "superres_model_env": model or None,
        "superres_model_present": bool(model and Path(model).is_file()),
        "honesty": HONESTY_NOTICE,
    }


def superres_model_info(model_path) -> dict | None:
    """(modello, scala) dal nome file, es. ``EDSR_x2.pb`` -> edsr/2.

    Riconosce i modelli di ``cv2.dnn_superres`` (EDSR, ESPCN, FSRCNN,
    LapSRN) e la scala ``x2``/``x3``/``x4`` nel nome. Restituisce
    ``None`` se il nome non e' riconoscibile: senza sapere modello e
    scala ``setModel`` non e' chiamabile in modo affidabile.
    """
    name = Path(str(model_path or "")).name.lower()
    model = next((m for m in _SUPERRES_MODELS if m in name), None)
    match = re.search(r"[x_]([234])(?:\.|_|$)", name)
    if model is None or match is None:
        return None
    return {"model": model, "scale": int(match.group(1)),
            "path": str(model_path)}


# ----------------------------------------------------------------------
# Lettura/validazione input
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


def _load_pil_image(source, options: EnhanceOptions):
    """(immagine PIL normalizzata, info input) da bytes/path/PIL."""
    try:
        from PIL import Image, ImageOps
    except ImportError as exc:
        raise EnhanceError(
            "Pillow assente: serve per decode/metriche/encode PNG "
            "(OpenCV da solo non basta in questo modulo)",
            code="dependency_missing") from exc
    info = {"format": "unknown", "bytes": None, "filename": None,
            "frames": 1}
    if hasattr(source, "convert") and hasattr(source, "size"):
        image = source.copy()
        info["format"] = (getattr(source, "format", None) or "pil").lower()
    else:
        if isinstance(source, (bytes, bytearray, memoryview)):
            data = bytes(source)
        else:
            path = Path(source).expanduser()
            if not path.is_file():
                raise EnhanceError(f"file non trovato: {path}",
                                   code="not_found")
            if path.stat().st_size > options.max_bytes:
                raise EnhanceError(
                    f"file troppo grande: {path.stat().st_size} byte > "
                    f"{options.max_bytes}", code="too_large")
            data = path.read_bytes()
            info["filename"] = path.name
        if not data:
            raise EnhanceError("immagine vuota", code="empty")
        if len(data) > options.max_bytes:
            raise EnhanceError(
                f"immagine troppo grande: {len(data)} byte > "
                f"{options.max_bytes}", code="too_large")
        info["format"] = _sniff_format(data)
        info["bytes"] = len(data)
        try:
            with Image.open(io.BytesIO(data)) as opened:
                info["frames"] = int(getattr(opened, "n_frames", 1) or 1)
                if opened.width * opened.height > options.max_pixels:
                    raise EnhanceError(
                        f"troppi pixel: {opened.width}x{opened.height} "
                        "(possibile decompression bomb)",
                        code="too_many_pixels")
                opened.seek(0)          # GIF animate: primo frame
                opened.load()
                image = ImageOps.exif_transpose(opened).copy()
        except EnhanceError:
            raise
        except Exception as exc:
            raise EnhanceError(f"immagine non decodificabile: {exc}",
                               code="decode_failed") from exc
    if image.width < 1 or image.height < 1:
        raise EnhanceError("dimensioni immagine non valide",
                           code="invalid_image")
    if image.width * image.height > options.max_pixels:
        raise EnhanceError("troppi pixel (possibile decompression bomb)",
                           code="too_many_pixels")
    info.update({"width": image.width, "height": image.height,
                 "mode": image.mode})
    # Normalizza: L resta L, alpha conservata, palette/CMYK -> RGB(A).
    if image.mode in ("RGBA", "LA") or (
            image.mode == "P" and "transparency" in image.info):
        image = image.convert("RGBA")
    elif image.mode == "L":
        pass
    elif image.mode != "RGB":
        image = image.convert("RGB")
    info["normalized_mode"] = image.mode
    return image, info


# ----------------------------------------------------------------------
# Metriche (stdlib su campione PIL, Laplaciano senza clipping)
# ----------------------------------------------------------------------
def _metrics_from_pil(image, sample_max: int = 256) -> dict:
    """Metriche su campione <=sample_max: veloce anche su frame grandi.

    Il Laplaciano e' calcolato pixel per pixel in Python puro sui
    valori di grigio (niente kernel PIL, che clipperebbe i negativi):
    varianza = nitidezza classica, MAD = proxy di rumore/bordi fini.
    """
    from PIL import Image
    gray = image.convert("L")
    sample = gray.copy()
    if max(sample.size) > sample_max:
        sample.thumbnail((sample_max, sample_max),
                         Image.Resampling.LANCZOS)
    w, h = sample.size
    pixels = list(sample.getdata())
    n = len(pixels) or 1
    mean = sum(pixels) / n
    variance = sum((v - mean) ** 2 for v in pixels) / n
    hist = [0] * 256
    for v in pixels:
        hist[v] += 1

    def percentile(frac: float) -> int:
        threshold, acc = frac * n, 0
        for value, count in enumerate(hist):
            acc += count
            if acc >= threshold:
                return value
        return 255

    entropy = -sum((c / n) * math.log2(c / n) for c in hist if c)
    laplacians, grad_sum, grad_count = [], 0, 0
    for y in range(h):
        row = y * w
        for x in range(w):
            if x + 1 < w:
                grad_sum += abs(pixels[row + x + 1] - pixels[row + x])
                grad_count += 1
            if 0 < x < w - 1 and 0 < y < h - 1:
                laplacians.append(
                    4 * pixels[row + x] - pixels[row + x - 1]
                    - pixels[row + x + 1] - pixels[row + x - w]
                    - pixels[row + x + w])
    if laplacians:
        lap_mean = sum(laplacians) / len(laplacians)
        lap_var = sum((v - lap_mean) ** 2
                      for v in laplacians) / len(laplacians)
        ordered = sorted(abs(v) for v in laplacians)
        noise_proxy = ordered[len(ordered) // 2] / 0.6745
    else:
        lap_var, noise_proxy = 0.0, 0.0
    saturation = 0.0
    if image.mode != "L":
        hsv = image.convert("HSV")
        hsv.thumbnail((sample_max, sample_max), Image.Resampling.LANCZOS)
        sat = list(hsv.getchannel("S").getdata())
        saturation = (sum(sat) / len(sat) / 255.0) if sat else 0.0
    return {
        "width": image.width, "height": image.height,
        "megapixels": round(image.width * image.height / 1e6, 4),
        "sample_width": w, "sample_height": h,
        "brightness": round(mean / 255.0, 4),
        "contrast": round(math.sqrt(variance) / 255.0, 4),
        "dynamic_range_p95_p5": percentile(0.95) - percentile(0.05),
        "sharpness_laplacian_var": round(lap_var, 2),
        "gradient_mean": round(grad_sum / grad_count, 3)
        if grad_count else 0.0,
        "noise_proxy": round(float(noise_proxy), 2),
        "saturation": round(saturation, 4),
        "entropy_bits": round(entropy, 3),
        "clipped_black_fraction": round(hist[0] / n, 4),
        "clipped_white_fraction": round(hist[255] / n, 4),
    }


def image_metrics(source, sample_max: int = 256) -> dict:
    """Metriche di bytes/path/immagine PIL (vedi modulo per le voci)."""
    image, _info = _load_pil_image(source, EnhanceOptions())
    return _metrics_from_pil(image, sample_max=max(16, int(sample_max)))


def needs_enhancement(source_or_metrics, *,
                      min_dimension: int = 640) -> dict:
    """Serve un enhance? Motivi espliciti da dimensioni e metriche."""
    metrics = source_or_metrics if isinstance(source_or_metrics, dict) \
        else image_metrics(source_or_metrics)
    reasons = []
    longest = max(metrics.get("width") or 0, metrics.get("height") or 0)
    if longest and longest < min_dimension:
        reasons.append(f"piccola: lato lungo {longest}px < "
                       f"{min_dimension}px")
    if (metrics.get("noise_proxy") or 0) > 18:
        reasons.append(f"rumore stimato alto (proxy "
                       f"{metrics['noise_proxy']})")
    if (metrics.get("contrast") or 1) < 0.16:
        reasons.append(f"contrasto basso ({metrics.get('contrast')})")
    if (metrics.get("sharpness_laplacian_var") or 0) < 120:
        reasons.append("nitidezza bassa (varianza Laplaciano "
                       f"{metrics.get('sharpness_laplacian_var')})")
    scale = 1.0
    if longest and longest < min_dimension:
        scale = min(4.0, math.ceil(min_dimension / longest * 2) / 2)
    return {"needed": bool(reasons), "reasons": reasons,
            "suggested_scale": scale, "metrics": metrics,
            "honesty": HONESTY_NOTICE}


# ----------------------------------------------------------------------
# Opzioni, dimensioni di uscita, piano automatico
# ----------------------------------------------------------------------
def _resolve_options(options, overrides) -> EnhanceOptions:
    opts = options or EnhanceOptions()
    if overrides:
        unknown = set(overrides) - set(EnhanceOptions.__dataclass_fields__)
        if unknown:
            raise EnhanceError(f"opzioni sconosciute: {sorted(unknown)}",
                               code="invalid_option")
        opts = replace(opts, **overrides)
    if opts.interpolation not in _INTERPOLATIONS:
        raise EnhanceError(
            f"interpolation deve essere {_INTERPOLATIONS}, non "
            f"{opts.interpolation!r}", code="invalid_option")
    if not (opts.scale and float(opts.scale) > 0):
        raise EnhanceError("scale deve essere > 0", code="invalid_option")
    for name in ("target_width", "target_height",
                 "target_min_dimension"):
        value = getattr(opts, name)
        if value is not None and int(value) < 1:
            raise EnhanceError(f"{name} deve essere >= 1",
                               code="invalid_option")
    clamp01 = lambda v: max(0.0, min(1.0, float(v)))  # noqa: E731
    return replace(
        opts, scale=float(opts.scale),
        denoise_strength=clamp01(opts.denoise_strength),
        contrast_strength=clamp01(opts.contrast_strength),
        sharpen_amount=max(0.0, min(2.0, float(opts.sharpen_amount))),
        sharpen_radius=max(0.3, min(8.0, float(opts.sharpen_radius))),
        clahe_clip_limit=max(0.5, min(8.0, float(opts.clahe_clip_limit))))


def _output_size(width: int, height: int, opts: EnhanceOptions):
    """Dimensioni di uscita con cap espliciti (mai esplosione pixel)."""
    warnings = []
    if opts.target_width or opts.target_height:
        if opts.target_width and opts.target_height:
            out_w, out_h = int(opts.target_width), int(opts.target_height)
        elif opts.target_width:
            out_w = int(opts.target_width)
            out_h = max(1, round(height * out_w / width))
        else:
            out_h = int(opts.target_height)
            out_w = max(1, round(width * out_h / height))
    else:
        scale = opts.scale
        if opts.target_min_dimension:
            scale = max(1.0, opts.target_min_dimension
                        / max(1, min(width, height)))
        if scale > 4.0:
            warnings.append(f"scale {scale:g} cappato a 4x: oltre "
                            "l'interpolazione aggiunge solo peso")
            scale = 4.0
        if scale < 1.0:
            warnings.append(f"scale {scale:g} < 1: ridimensionamento, "
                            "non upscale")
        out_w = max(1, round(width * scale))
        out_h = max(1, round(height * scale))
    cap = min(1.0, opts.max_output_dimension / max(out_w, out_h),
              math.sqrt(opts.max_output_pixels / (out_w * out_h)))
    if cap < 1.0:
        warnings.append(
            f"uscita cappata a {opts.max_output_dimension}px/"
            f"{opts.max_output_pixels} pixel: {out_w}x{out_h} -> "
            f"{max(1, int(out_w * cap))}x{max(1, int(out_h * cap))}")
        out_w = max(1, int(out_w * cap))
        out_h = max(1, int(out_h * cap))
    effective = round(math.sqrt((out_w * out_h) / (width * height)), 4)
    return out_w, out_h, effective, warnings


def _plan(metrics: dict, opts: EnhanceOptions) -> dict:
    """Quali passi applicare: auto da metriche, o come richiesto."""
    plan = {}
    checks = {
        "denoise": (opts.denoise_strength > 0,
                    metrics["noise_proxy"] > 18,
                    f"proxy rumore {metrics['noise_proxy']}"),
        "contrast": (opts.contrast_strength > 0,
                     metrics["contrast"] < 0.20
                     or metrics["dynamic_range_p95_p5"] < 150,
                     f"contrasto {metrics['contrast']}, range "
                     f"p95-p5 {metrics['dynamic_range_p95_p5']}"),
        "sharpen": (opts.sharpen_amount > 0,
                    metrics["sharpness_laplacian_var"] < 900,
                    "varianza Laplaciano "
                    f"{metrics['sharpness_laplacian_var']}"),
    }
    for name, (enabled, justified, detail) in checks.items():
        if not enabled:
            plan[name] = {"apply": False,
                          "reason": "forza 0: disattivato dal chiamante"}
        elif opts.auto and not justified:
            plan[name] = {"apply": False,
                          "reason": f"auto: non giustificato ({detail})"}
        else:
            plan[name] = {"apply": True,
                          "reason": (f"auto: {detail}" if opts.auto
                                     else "richiesto (auto=False)")}
    return plan


def _step(name, applied, detail):
    return {"name": name, "applied": bool(applied), "detail": detail}


# ----------------------------------------------------------------------
# Motore PIL (fallback sempre disponibile con Pillow)
# ----------------------------------------------------------------------
def _pil_pipeline(image, out_size, opts, plan, scale_eff):
    from PIL import Image, ImageFilter
    steps, warnings = [], []
    resampling = (Image.Resampling.LANCZOS
                  if opts.interpolation == "lanczos"
                  else Image.Resampling.BICUBIC)
    work = image
    if plan["denoise"]["apply"]:
        size = 5 if opts.denoise_strength >= 0.8 else 3
        alpha = min(1.0, 0.25 + 0.75 * opts.denoise_strength)
        work = Image.blend(work, work.filter(ImageFilter.MedianFilter(size)),
                           alpha)
        steps.append(_step("denoise", True,
                           f"PIL MedianFilter({size}) blend alpha="
                           f"{alpha:.2f}; {plan['denoise']['reason']}"))
    else:
        steps.append(_step("denoise", False, plan["denoise"]["reason"]))
    if plan["contrast"]["apply"]:
        # LUT unica da luminanza (percentili 1/99) su tutti i canali:
        # l'autocontrast per-canale di PIL sposterebbe le tinte.
        hist = work.convert("L").histogram()
        total = sum(hist) or 1
        lo = hi = None
        acc = 0
        for value, count in enumerate(hist):
            acc += count
            if lo is None and acc >= 0.01 * total:
                lo = value
            if acc >= 0.99 * total:
                hi = value
                break
        lo, hi = lo or 0, hi if hi is not None else 255
        if hi > lo:
            lut = [max(0, min(255, round((i - lo) * 255 / (hi - lo))))
                   for i in range(256)]
            stretched = work.point(lut * len(work.getbands()))
        else:
            stretched = work
        work = Image.blend(work, stretched, opts.contrast_strength)
        steps.append(_step(
            "contrast", True,
            f"PIL stretch luminanza p1={lo} p99={hi} (LUT unica) "
            "blend alpha="
            f"{opts.contrast_strength:.2f}"
            + (" (CLAHE non esiste in PIL: approssimato)"
               if opts.clahe else "")
            + f"; {plan['contrast']['reason']}"))
    else:
        steps.append(_step("contrast", False, plan["contrast"]["reason"]))
    if out_size != work.size:
        work = work.resize(out_size, resampling)
        steps.append(_step("upscale", True,
                           f"PIL {opts.interpolation} "
                           f"{image.width}x{image.height} -> "
                           f"{out_size[0]}x{out_size[1]} "
                           f"({scale_eff:g}x)"))
    else:
        steps.append(_step("upscale", False,
                           "dimensioni gia' quelle di uscita"))
    if plan["sharpen"]["apply"]:
        radius = max(0.8, opts.sharpen_radius * max(1.0, scale_eff) / 1.5)
        percent = int(round(opts.sharpen_amount * 120))
        # threshold=0: con 2 lo sharpen non agirebbe proprio sui
        # frame sfocati a basso contrasto (gradienti < 2 livelli).
        work = work.filter(ImageFilter.UnsharpMask(
            radius=radius, percent=percent, threshold=0))
        steps.append(_step("sharpen", True,
                           f"PIL UnsharpMask radius={radius:.1f} "
                           f"percent={percent} threshold=0; "
                           f"{plan['sharpen']['reason']}"))
    else:
        steps.append(_step("sharpen", False, plan["sharpen"]["reason"]))
    detail = {"engine": "pillow", "interpolation": opts.interpolation,
              "dnn_superres_used": False, "model": None}
    return work, steps, detail, warnings


# ----------------------------------------------------------------------
# Motore OpenCV (lazy; dnn_superres solo con modello locale presente)
# ----------------------------------------------------------------------
def _resolve_model_path(opts: EnhanceOptions):
    raw = opts.model_path or os.environ.get(MODEL_ENV_VAR, "").strip()
    return Path(raw).expanduser() if raw else None


def _cv2_upscale(cv2, img, out_size, opts, warnings):
    """dnn_superres se modello presente/valido, altrimenti resize."""
    interp = (cv2.INTER_LANCZOS4 if opts.interpolation == "lanczos"
              else cv2.INTER_CUBIC)
    interp_name = ("INTER_LANCZOS4" if opts.interpolation == "lanczos"
                   else "INTER_CUBIC")
    model_path = _resolve_model_path(opts)
    if model_path is not None:
        info = superres_model_info(model_path)
        problem = None
        if not model_path.is_file():
            problem = f"modello superres non trovato: {model_path}"
        elif info is None:
            problem = (f"nome modello non riconosciuto ({model_path.name}): "
                       "atteso es. EDSR_x2.pb / FSRCNN_x3.pb")
        elif not hasattr(cv2, "dnn_superres"):
            problem = "cv2.dnn_superres assente in questa build OpenCV"
        if problem:
            if opts.strict_model:
                raise EnhanceError(problem, code="model_unavailable")
            warnings.append(problem + "; fallback a resize classico")
        else:
            try:
                sr = cv2.dnn_superres.DnnSuperResImpl_create()
                sr.readModel(str(model_path))
                sr.setModel(info["model"], info["scale"])
                up = sr.upsample(img)
                detail = (f"OpenCV dnn_superres {info['model']} "
                          f"x{info['scale']} ({model_path.name})")
                if (up.shape[1], up.shape[0]) != out_size:
                    up = cv2.resize(up, out_size, interpolation=interp)
                    detail += (f" + resize {interp_name} a "
                               f"{out_size[0]}x{out_size[1]}")
                return up, detail, info
            except EnhanceError:
                raise
            except Exception as exc:
                if opts.strict_model:
                    raise EnhanceError(
                        f"dnn_superres fallito: {type(exc).__name__}: "
                        f"{exc}", code="model_unavailable") from exc
                warnings.append(
                    f"dnn_superres fallito ({type(exc).__name__}: {exc}); "
                    "fallback a resize classico")
    return (cv2.resize(img, out_size, interpolation=interp),
            f"OpenCV resize {interp_name}", None)


def _cv2_pipeline(image, out_size, opts, plan, scale_eff, cv2):
    import numpy as np
    steps, warnings = [], []
    gray_mode = image.mode == "L"
    array = np.asarray(image)
    img = array if gray_mode else cv2.cvtColor(array, cv2.COLOR_RGB2BGR)
    if plan["denoise"]["apply"]:
        if image.width * image.height > 4_000_000:
            steps.append(_step("denoise", False,
                               "saltato: fastNlMeans troppo lento oltre "
                               "4 MP in runtime"))
            warnings.append("denoise OpenCV saltato su immagine >4 MP")
        else:
            h = 3.0 + 17.0 * opts.denoise_strength
            img = (cv2.fastNlMeansDenoising(img, None, h, 7, 21)
                   if gray_mode else
                   cv2.fastNlMeansDenoisingColored(img, None, h, h, 7, 21))
            steps.append(_step("denoise", True,
                               f"OpenCV fastNlMeans h={h:.1f}; "
                               f"{plan['denoise']['reason']}"))
    else:
        steps.append(_step("denoise", False, plan["denoise"]["reason"]))
    if plan["contrast"]["apply"]:
        if opts.clahe:
            clahe = cv2.createCLAHE(clipLimit=opts.clahe_clip_limit,
                                    tileGridSize=(8, 8))
            if gray_mode:
                stretched = clahe.apply(img)
            else:
                lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
                channels = list(cv2.split(lab))
                channels[0] = clahe.apply(channels[0])
                stretched = cv2.cvtColor(cv2.merge(channels),
                                         cv2.COLOR_LAB2BGR)
            name = (f"OpenCV CLAHE clipLimit={opts.clahe_clip_limit:g} "
                    "tile 8x8 su canale L")
        else:
            stretched = cv2.normalize(img, None, 0, 255,
                                      cv2.NORM_MINMAX)
            name = "OpenCV normalize NORM_MINMAX (stretch)"
        if opts.contrast_strength < 1.0:
            img = cv2.addWeighted(img, 1.0 - opts.contrast_strength,
                                  stretched, opts.contrast_strength, 0)
            name += f" blend alpha={opts.contrast_strength:.2f}"
        else:
            img = stretched
        steps.append(_step("contrast", True,
                           f"{name}; {plan['contrast']['reason']}"))
    else:
        steps.append(_step("contrast", False, plan["contrast"]["reason"]))
    model_info = None
    if out_size != (img.shape[1], img.shape[0]):
        img, detail, model_info = _cv2_upscale(cv2, img, out_size, opts,
                                               warnings)
        steps.append(_step("upscale", True,
                           f"{detail}: {image.width}x{image.height} -> "
                           f"{out_size[0]}x{out_size[1]} ({scale_eff:g}x)"))
    else:
        steps.append(_step("upscale", False,
                           "dimensioni gia' quelle di uscita"))
    if plan["sharpen"]["apply"]:
        sigma = max(0.8, opts.sharpen_radius * max(1.0, scale_eff) / 1.5)
        blur = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma)
        img = cv2.addWeighted(img, 1.0 + opts.sharpen_amount, blur,
                              -opts.sharpen_amount, 0)
        steps.append(_step("sharpen", True,
                           f"OpenCV unsharp GaussianBlur sigma="
                           f"{sigma:.1f} amount={opts.sharpen_amount:g}; "
                           f"{plan['sharpen']['reason']}"))
    else:
        steps.append(_step("sharpen", False, plan["sharpen"]["reason"]))
    from PIL import Image
    rgb = img if gray_mode else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = Image.fromarray(np.ascontiguousarray(rgb))
    detail = {"engine": "opencv",
              "opencv_version": str(getattr(cv2, "__version__", "?")),
              "interpolation": opts.interpolation,
              "dnn_superres_used": model_info is not None,
              "model": model_info}
    return result, steps, detail, warnings


# ----------------------------------------------------------------------
# API principale
# ----------------------------------------------------------------------
def enhance_image(source, options: EnhanceOptions | None = None, *,
                  cv2_module=None, **overrides) -> EnhanceResult:
    """Migliora bytes/path/immagine PIL; restituisce PNG + report.

    ``cv2_module`` e' iniettabile per i test offline; di default
    OpenCV viene importato lazy solo se ``prefer_opencv`` e presente,
    altrimenti (o se fallisce) si usa il fallback PIL dichiarato nel
    report. Vedi :class:`EnhanceOptions` per i parametri.
    """
    started = time.perf_counter()
    opts = _resolve_options(options, overrides)
    image, info = _load_pil_image(source, opts)
    warnings = []
    if info.get("frames", 1) > 1:
        warnings.append(f"immagine animata ({info['frames']} frame): "
                        "migliorato solo il primo frame")
    before = _metrics_from_pil(image)
    out_w, out_h, scale_eff, size_warnings = _output_size(
        image.width, image.height, opts)
    warnings.extend(size_warnings)
    plan = _plan(before, opts)

    # Alpha: processa RGB/L, ridimensiona l'alpha a parte e ricomponi.
    alpha = image.getchannel("A") if image.mode == "RGBA" else None
    work = image.convert("RGB") if alpha is not None else image

    result_image = steps = engine_detail = None
    if opts.prefer_opencv or cv2_module is not None:
        cv2 = cv2_module
        if cv2 is None:
            try:
                import cv2 as _cv2  # lazy: solo quando serve davvero
                cv2 = _cv2
            except ImportError:
                warnings.append("OpenCV assente: fallback PIL")
        if cv2 is not None:
            try:
                result_image, steps, engine_detail, engine_warnings = \
                    _cv2_pipeline(work, (out_w, out_h), opts, plan,
                                  scale_eff, cv2)
                warnings.extend(engine_warnings)
            except EnhanceError:
                raise
            except Exception as exc:
                warnings.append(
                    f"OpenCV fallito ({type(exc).__name__}: {exc}); "
                    "fallback PIL")
                result_image = None
    if result_image is None:
        result_image, steps, engine_detail, engine_warnings = \
            _pil_pipeline(work, (out_w, out_h), opts, plan, scale_eff)
        warnings.extend(engine_warnings)
    if alpha is not None:
        from PIL import Image
        resized_alpha = alpha.resize((out_w, out_h),
                                     Image.Resampling.LANCZOS)
        result_image = result_image.convert("RGBA")
        result_image.putalpha(resized_alpha)

    buffer = io.BytesIO()
    result_image.save(buffer, format="PNG")   # EXIF non propagato
    png_bytes = buffer.getvalue()
    after = _metrics_from_pil(result_image)
    comparable_after = after
    if result_image.size != image.size:
        from PIL import Image
        comparable_after = _metrics_from_pil(result_image.resize(
            image.size, Image.Resampling.LANCZOS))
    delta = {
        key: round(comparable_after[key] - before[key], 4)
        for key in ("brightness", "contrast", "dynamic_range_p95_p5",
                    "sharpness_laplacian_var", "gradient_mean",
                    "noise_proxy", "saturation", "entropy_bits")}
    report = {
        "ok": True,
        "engine": engine_detail["engine"],
        "engine_detail": engine_detail,
        "input": info,
        "output": {"format": "png", "width": result_image.width,
                   "height": result_image.height,
                   "mode": result_image.mode, "bytes": len(png_bytes)},
        "scale_requested": opts.scale,
        "scale_effective": scale_eff,
        "options": {
            "interpolation": opts.interpolation, "auto": opts.auto,
            "denoise_strength": opts.denoise_strength,
            "sharpen_amount": opts.sharpen_amount,
            "contrast_strength": opts.contrast_strength,
            "clahe": opts.clahe,
            "model_path": str(_resolve_model_path(opts) or "") or None},
        "steps": steps,
        "metrics": {
            "before": before, "after": after,
            "comparable_after": comparable_after,
            "comparable_delta": delta,
            "note": "il delta onesto e' comparable_delta (uscita "
                    "riportata alle dimensioni originali): la "
                    "nitidezza a risoluzione diversa non e' "
                    "direttamente confrontabile"},
        "warnings": warnings,
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
        "honesty": HONESTY_NOTICE,
        "integration": "passa png_bytes a lens.analyze_image / "
                       "frame_search.extract_frame_features, oppure "
                       "usa enhance_before_lens / "
                       "enhance_before_frame_search",
    }
    return EnhanceResult(png_bytes=png_bytes, report=report)


def enhance_bytes(data: bytes, **kwargs) -> EnhanceResult:
    """Alias esplicito di :func:`enhance_image` per i byte di un frame."""
    return enhance_image(data, **kwargs)


def prepare_for_analysis(source, *, min_dimension: int = 640,
                         **kwargs) -> EnhanceResult:
    """Enhance tarato per lens/frame_search: lato lungo >= min_dimension.

    La scala e' quella minima (cappata a 4x) per portare il lato lungo
    a ``min_dimension``; se l'immagine e' gia' grande la scala resta 1
    e agiscono solo denoise/contrasto/sharpen giustificati dalle
    metriche (``auto=True`` di default).
    """
    opts = _resolve_options(kwargs.pop("options", None), kwargs)
    image, _info = _load_pil_image(source, opts)
    longest = max(image.width, image.height)
    scale = 1.0 if longest >= min_dimension else min(
        4.0, min_dimension / longest)
    return enhance_image(image, replace(opts, scale=scale,
                                        target_width=None,
                                        target_height=None,
                                        target_min_dimension=None))


def enhance_before_lens(source, *, enhance_kwargs: dict | None = None,
                        **lens_kwargs) -> dict:
    """Enhance, poi ``lens.analyze_image`` sui byte migliorati.

    Restituisce ``{analysis, enhance_report, png_bytes}``: l'analisi
    descrive l'immagine migliorata, il report dichiara cosa e' stato
    fatto (e che nessun dettaglio reale e' stato creato).
    """
    from . import lens
    result = enhance_image(source, **(enhance_kwargs or {}))
    return {"analysis": lens.analyze_image(result.png_bytes,
                                           **lens_kwargs),
            "enhance_report": result.report,
            "png_bytes": result.png_bytes}


def enhance_before_frame_search(source, *,
                                enhance_kwargs: dict | None = None,
                                **frame_kwargs) -> dict:
    """Enhance, poi ``frame_search.extract_frame_features``.

    Restituisce ``{features, enhance_report, png_bytes}``. Attenzione
    onesta: l'hash percettivo nelle features e' quello del frame
    migliorato; per il confronto con le thumbnail l'upscale conta
    poco (l'hash e' invariante alla scala) ma sharpen/contrasto
    possono spostarlo di qualche bit.
    """
    from . import frame_search
    result = enhance_image(source, **(enhance_kwargs or {}))
    return {"features": frame_search.extract_frame_features(
                result.png_bytes, **frame_kwargs),
            "enhance_report": result.report,
            "png_bytes": result.png_bytes}
