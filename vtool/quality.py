"""Verifica qualita'/risoluzione: distingue 8K reale da upscale sospetto.

Onesta' tecnica: questo modulo NON crea 8K dal nulla e nessun upscale
aggiunge dettaglio reale che la sorgente non aveva. Qui si misura solo
cio' che c'e': risoluzione effettiva del file, bitrate per pixel,
nitidezza (varianza del Laplaciano) e contenuto in alta frequenza dei
frame campionati. Un contenitore 7680x4320 con bitrate bassissimo e
frame morbidi e' quasi certamente un upscale di una sorgente minore.
Le soglie sono euristiche: il badge e' un indizio, non una prova.
"""
from __future__ import annotations

import math
from pathlib import Path

NOTE = ("Verifica soltanto: non crea 8K dal nulla e un upscale non "
        "aggiunge dettaglio reale assente nella sorgente.")

# (larghezza min, altezza min, etichetta) dalla piu' alta alla piu' bassa.
_TIERS = [(7680, 4320, "8K"), (3840, 2160, "4K"), (2560, 1440, "2K"),
          (1920, 1080, "Full HD"), (1280, 720, "HD"), (854, 480, "SD")]


def classify_resolution(width, height) -> str:
    """Etichetta di risoluzione da dimensioni pixel (8K/4K/2K/...)."""
    try:
        w, h = int(width or 0), int(height or 0)
    except (TypeError, ValueError):
        return "sconosciuta"
    if w <= 0 or h <= 0:
        return "sconosciuta"
    for min_w, min_h, label in _TIERS:
        if w >= min_w or h >= min_h:
            return label
    return "bassa"


def is_8k(width, height) -> bool:
    """True solo per vero 8K UHD/DCI (7680x4320 o 8192x4320 circa)."""
    try:
        return int(width or 0) >= 7680 and int(height or 0) >= 4320
    except (TypeError, ValueError):
        return False


def upscale_suspicion(width, height, bitrate_bps=None, sharpness=None,
                      highfreq=None, fps: float = 30.0) -> dict:
    """Stima euristica [0,1] che un file 8K sia un upscale.

    Segnali (ognuno facoltativo): bitrate per pixel per frame
    (``bitrate_bps`` / (w*h*fps)), ``sharpness`` = varianza del
    Laplaciano dei frame, ``highfreq`` = frazione di energia FFT in
    alta frequenza in [0,1]. Senza segnali lo score resta prudente
    (0.25, "dati insufficienti") invece di fingere certezza.
    """
    w, h = int(width or 0), int(height or 0)
    reasons: list[str] = []
    if not is_8k(w, h):
        return {"score": 0.0, "badge": "non 8K", "is_8k": False,
                "resolution": classify_resolution(w, h),
                "reasons": [f"{w}x{h} sotto la soglia 8K (7680x4320)"],
                "note": NOTE}
    signals: list[float] = []
    if bitrate_bps:
        bpp = float(bitrate_bps) / (w * h * max(1.0, float(fps or 30)))
        # 8K "vero" ben codificato: ~0.05-0.15 bit/pixel/frame (HEVC/AV1
        # efficienti stanno in basso, H.264 piu' in alto).
        if bpp < 0.015:
            signals.append(0.9)
            reasons.append(f"bitrate per pixel bassissimo ({bpp:.3f} bpp)")
        elif bpp < 0.03:
            signals.append(0.6)
            reasons.append(f"bitrate per pixel basso ({bpp:.3f} bpp)")
        elif bpp < 0.05:
            signals.append(0.3)
            reasons.append(f"bitrate per pixel modesto ({bpp:.3f} bpp)")
        else:
            signals.append(0.05)
            reasons.append(f"bitrate per pixel adeguato ({bpp:.3f} bpp)")
    if sharpness is not None:
        # Frame 8K nativi nitidi: varianza Laplaciano spesso > 200;
        # upscale da 1080p/4K resta morbido nonostante i pixel in piu'.
        if sharpness < 40:
            signals.append(0.85)
            reasons.append(f"frame molto morbidi (nitidezza {sharpness:.0f})")
        elif sharpness < 100:
            signals.append(0.55)
            reasons.append(f"nitidezza bassa per 8K ({sharpness:.0f})")
        elif sharpness < 200:
            signals.append(0.25)
            reasons.append(f"nitidezza discreta ({sharpness:.0f})")
        else:
            signals.append(0.05)
            reasons.append(f"nitidezza alta ({sharpness:.0f})")
    if highfreq is not None:
        if highfreq < 0.01:
            signals.append(0.85)
            reasons.append(f"quasi nessuna alta frequenza ({highfreq:.3f})")
        elif highfreq < 0.03:
            signals.append(0.5)
            reasons.append(f"alta frequenza scarsa ({highfreq:.3f})")
        elif highfreq < 0.06:
            signals.append(0.2)
            reasons.append(f"alta frequenza presente ({highfreq:.3f})")
        else:
            signals.append(0.05)
            reasons.append(f"alta frequenza ricca ({highfreq:.3f})")
    if not signals:
        score = 0.25
        reasons.append("dati insufficienti: servono bitrate o frame campione")
    else:
        score = sum(signals) / len(signals)
    badge = "8K sospetto upscale" if score >= 0.5 else "8K reale"
    return {"score": round(score, 3), "badge": badge, "is_8k": True,
            "resolution": "8K", "reasons": reasons, "note": NOTE}


def _frame_metrics(frame, cv2, np) -> tuple[float, float]:
    """(nitidezza Laplaciano, frazione energia FFT in alta frequenza)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    small = cv2.resize(gray, (256, 256)).astype(np.float64)
    power = np.abs(np.fft.fftshift(np.fft.fft2(small))) ** 2
    yy, xx = np.mgrid[-128:128, -128:128]
    radius = np.sqrt(xx ** 2 + yy ** 2)
    total = float(power.sum()) or 1.0
    highfreq = float(power[radius > 64].sum()) / total
    return sharpness, highfreq


def verify_media(path, expected_height=None) -> dict:
    """Verifica un file video locale: risoluzione reale e badge 8K.

    Con OpenCV: dimensioni/fps/durata dal contenitore, fino a 5 frame
    campionati per nitidezza e alta frequenza, bitrate stimato da
    dimensione file/durata. Senza OpenCV (o file illeggibile): solo
    dimensione su disco e badge "non verificabile", senza inventare
    una risoluzione. ``expected_height`` segnala scostamenti (es.
    scaricato a 2160 ma atteso 4320).
    """
    target = Path(path).expanduser()
    result = {"path": str(target), "exists": target.is_file(),
              "size_bytes": target.stat().st_size if target.is_file() else 0,
              "width": None, "height": None, "fps": None,
              "duration": None, "bitrate_bps": None, "sharpness": None,
              "highfreq": None, "resolution": "sconosciuta",
              "is_8k": False, "badge": "non verificabile",
              "suspicion": None, "reasons": [], "note": NOTE}
    if not result["exists"]:
        result["reasons"].append("file non trovato")
        return result
    try:
        import cv2
        import numpy as np
    except ImportError:
        result["reasons"].append(
            "OpenCV assente: risoluzione non verificabile, solo dimensione file")
        return result
    cap = cv2.VideoCapture(str(target))
    if not cap.isOpened():
        result["reasons"].append("contenitore non leggibile da OpenCV")
        return result
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or None
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = frames / fps if fps and frames > 0 else None
        sharp_values, highfreq_values = [], []
        if frames > 0:
            for index in [int(frames * f) for f in (0.1, 0.3, 0.5, 0.7, 0.9)]:
                cap.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, frame = cap.read()
                if ok and frame is not None:
                    sharp, high = _frame_metrics(frame, cv2, np)
                    sharp_values.append(sharp)
                    highfreq_values.append(high)
    finally:
        cap.release()
    result.update({"width": width or None, "height": height or None,
                   "fps": round(fps, 3) if fps else None,
                   "duration": round(duration, 2) if duration else None})
    if duration:
        result["bitrate_bps"] = int(result["size_bytes"] * 8 / duration)
    if sharp_values:
        result["sharpness"] = round(sum(sharp_values) / len(sharp_values), 2)
        result["highfreq"] = round(
            sum(highfreq_values) / len(highfreq_values), 4)
    suspicion = upscale_suspicion(
        width, height, bitrate_bps=result["bitrate_bps"],
        sharpness=result["sharpness"], highfreq=result["highfreq"],
        fps=fps or 30.0)
    result.update({"resolution": classify_resolution(width, height),
                   "is_8k": is_8k(width, height),
                   "badge": suspicion["badge"], "suspicion": suspicion,
                   "reasons": list(suspicion["reasons"])})
    if expected_height and height and int(expected_height) != height:
        result["reasons"].append(
            f"altezza reale {height}px diversa dall'attesa "
            f"{int(expected_height)}px")
    if not math.isfinite(result["size_bytes"]):
        result["reasons"].append("dimensione file anomala")
    return result
