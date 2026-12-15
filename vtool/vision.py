"""Analisi visiva avanzata: OpenCV + YOLOv5 (opzionale, guardata).

Pipeline completa per thumbnail e frame video:

1. **Preprocessing OpenCV** — resize/letterbox a 640px, miglioramento
   contrasto CLAHE sul canale L (spazio LAB), misura di nitidezza
   (varianza del Laplaciano), densità dei bordi (Canny), luminosità,
   saturazione, colori dominanti (k-means), "scene score" complessivo.
2. **YOLOv5 multi-scala** — inferenza a 640 e 320 px, fusione delle
   detection con Non-Maximum Suppression (IoU) implementata qui,
   classi COCO generiche con confidenza e bounding box normalizzate.
3. **Rilevanza rispetto alla query** — parole chiave italiane/inglesi
   mappate a classi COCO (persona→person, camion→truck, …): se cerchi
   "camion", thumbnail con camion salgono nel ranking.
4. **Frame campionati** — da video locale o URL diretto, campiona N
   frame equidistanti e aggrega detection e qualità nel tempo.
5. **Cache** in memoria per URL, così ricerche ripetute non rianalizzano.

IMPORTANTE: nessun riconoscimento facciale e nessuna identificazione
di persone. YOLOv5 rileva solo classi generiche ("person", "car"…),
mai chi è una persona.

Tutto opzionale con import guardati: senza OpenCV/torch il tool
funziona in modalità testuale completa e ogni funzione restituisce
un dizionario con ``error`` esplicito invece di sollevare eccezioni.
"""
from __future__ import annotations

import hashlib
import urllib.request

_model = None
_model_failed = False
_cache: dict[str, dict] = {}
CACHE_MAX = 256

# Parole chiave (IT/EN) -> classi COCO, per la rilevanza alla query.
QUERY_TO_COCO = {
    "persona": "person", "persone": "person", "person": "person",
    "uomo": "person", "donna": "person", "gente": "person",
    "auto": "car", "macchina": "car", "car": "car",
    "camion": "truck", "truck": "truck", "tir": "truck",
    "moto": "motorcycle", "motorcycle": "motorcycle",
    "bicicletta": "bicycle", "bici": "bicycle", "bicycle": "bicycle",
    "autobus": "bus", "bus": "bus", "treno": "train", "train": "train",
    "aereo": "airplane", "airplane": "airplane",
    "barca": "boat", "nave": "boat", "boat": "boat",
    "cane": "dog", "dog": "dog", "gatto": "cat", "cat": "cat",
    "cavallo": "horse", "uccello": "bird", "bird": "bird",
    "computer": "laptop", "laptop": "laptop", "telefono": "cell phone",
    "cellulare": "cell phone", "tv": "tv", "televisione": "tv",
    "sedia": "chair", "tavolo": "dining table",
}


def available() -> dict:
    """Stato delle dipendenze visive, per il comando doctor."""
    status = {"opencv": False, "numpy": False, "torch": False,
              "yolov5": False, "device": "cpu"}
    try:
        import cv2  # noqa: F401
        status["opencv"] = True
    except ImportError:
        pass
    try:
        import numpy  # noqa: F401
        status["numpy"] = True
    except ImportError:
        pass
    try:
        import torch
        status["torch"] = True
        status["yolov5"] = True  # via torch.hub ultralytics/yolov5
        if torch.cuda.is_available():
            status["device"] = "cuda"
    except ImportError:
        pass
    status["cache"] = len(_cache)
    return status


def _load_model():
    global _model, _model_failed
    if _model is not None or _model_failed:
        return _model
    try:
        import torch
        _model = torch.hub.load("ultralytics/yolov5", "yolov5s",
                                trust_repo=True, verbose=False)
        _model.conf = 0.30
        _model.iou = 0.45
        if torch.cuda.is_available():
            _model.to("cuda")
    except Exception:
        _model_failed = True
        _model = None
    return _model


# ----------------------------------------------------------------------
# Preprocessing OpenCV
# ----------------------------------------------------------------------
def _letterbox(img, size: int = 640):
    """Ridimensiona mantenendo aspect ratio, padding grigio 114."""
    import cv2
    h, w = img.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = cv2.copyMakeBorder(
        resized, (size - nh) // 2, size - nh - (size - nh) // 2,
        (size - nw) // 2, size - nw - (size - nw) // 2,
        cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return canvas


def _enhance_clahe(img):
    """CLAHE sul canale L (LAB): contrasto locale senza bruciare."""
    import cv2
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return cv2.cvtColor(cv2.merge((clahe.apply(l_ch), a_ch, b_ch)),
                        cv2.COLOR_LAB2BGR)


def image_quality(img) -> dict:
    """Metriche di qualità/scena con OpenCV (nessun modello richiesto)."""
    import cv2
    import numpy as np
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    edges = cv2.Canny(gray, 60, 160)
    edge_density = float((edges > 0).mean())
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    brightness = float(hsv[:, :, 2].mean()) / 255.0
    saturation = float(hsv[:, :, 1].mean()) / 255.0
    contrast = float(gray.std()) / 128.0
    # Colori dominanti via k-means su campione ridotto.
    small = cv2.resize(img, (64, 64)).reshape(-1, 3).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, labels, centers = cv2.kmeans(
        small, 4, None, criteria, 1, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(labels.flatten(), minlength=4)
    order = counts.argsort()[::-1]
    dominant = []
    for idx in order:
        b, g, r = (int(c) for c in centers[idx])
        dominant.append({"hex": f"#{r:02x}{g:02x}{b:02x}",
                         "share": round(float(counts[idx]) / len(small), 3)})
    sharpness = min(1.0, blur_var / 500.0)
    scene = max(0.0, min(1.0, 0.4 * sharpness + 0.3 * min(1.0, edge_density * 6)
                         + 0.3 * min(1.0, contrast)))
    return {
        "sharpness": round(sharpness, 3),
        "blur_variance": round(blur_var, 1),
        "edge_density": round(edge_density, 4),
        "brightness": round(brightness, 3),
        "saturation": round(saturation, 3),
        "contrast": round(min(1.0, contrast), 3),
        "dominant_colors": dominant,
        "scene_score": round(scene, 3),
    }


# ----------------------------------------------------------------------
# YOLOv5 multi-scala + NMS
# ----------------------------------------------------------------------
def _iou(a: dict, b: dict) -> float:
    x1 = max(a["x1"], b["x1"]); y1 = max(a["y1"], b["y1"])
    x2 = min(a["x2"], b["x2"]); y2 = min(a["y2"], b["y2"])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a["x2"] - a["x1"]) * max(0.0, a["y2"] - a["y1"])
    area_b = max(0.0, b["x2"] - b["x1"]) * max(0.0, b["y2"] - b["y1"])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _nms(detections: list[dict], iou_threshold: float = 0.45) -> list[dict]:
    """Non-Maximum Suppression per classe, ordinata per confidenza."""
    kept: list[dict] = []
    for det in sorted(detections, key=lambda d: -d["confidence"]):
        if all(det["label"] != k["label"] or _iou(det, k) < iou_threshold
               for k in kept):
            kept.append(det)
    return kept


def _detect(model, rgb, size: int) -> list[dict]:
    h, w = rgb.shape[:2]
    results = model(rgb, size=size)
    out = []
    for x1, y1, x2, y2, conf, cls in results.xyxy[0].tolist():
        out.append({
            "label": model.names[int(cls)],
            "confidence": round(float(conf), 3),
            "x1": round(float(x1) / w, 4), "y1": round(float(y1) / h, 4),
            "x2": round(float(x2) / w, 4), "y2": round(float(y2) / h, 4),
        })
    return out


def query_relevance(detections: list[dict], query: str) -> float:
    """Quanto le detection rispondono alle parole chiave della query."""
    if not query or not detections:
        return 0.0
    wanted = {QUERY_TO_COCO[w] for w in query.lower().split()
              if w in QUERY_TO_COCO}
    if not wanted:
        return 0.0
    hits = [d["confidence"] for d in detections if d["label"] in wanted]
    return round(min(1.0, sum(hits) / max(1, len(wanted))), 3) if hits else 0.0


def analyze_image(img, query: str = "") -> dict:
    """Analisi completa di un'immagine BGR (ndarray OpenCV)."""
    quality = image_quality(img)
    model = _load_model()
    detections: list[dict] = []
    if model is not None:
        enhanced = _enhance_clahe(_letterbox(img, 640))
        rgb = enhanced[:, :, ::-1]
        raw = _detect(model, rgb, 640) + _detect(model, rgb, 320)
        detections = _nms(raw)
    relevance = query_relevance(detections, query)
    det_signal = min(1.0, sum(d["confidence"] for d in detections) / 2.0)
    signal = round(min(1.0, 0.45 * det_signal + 0.35 * relevance
                       + 0.20 * quality["scene_score"]), 3)
    return {
        "detections": detections,
        "labels": sorted({d["label"] for d in detections}),
        "quality": quality,
        "query_relevance": relevance,
        "signal": signal,
        "yolo": model is not None,
    }


def _fetch_image(url: str):
    import cv2
    import numpy as np
    req = urllib.request.Request(url, headers={"User-Agent": "VTool/0.2"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = np.frombuffer(resp.read(), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("immagine non decodificabile")
    return img


def analyze_thumbnail(url: str, query: str = "") -> dict:
    """Analizza una thumbnail (con cache). Mai identificazione volti."""
    if not url:
        return {"detections": [], "signal": 0.0, "error": "no thumbnail"}
    key = hashlib.sha256(f"{url}|{query.lower()}".encode()).hexdigest()
    if key in _cache:
        return dict(_cache[key], cached=True)
    try:
        import cv2  # noqa: F401
    except ImportError:
        return {"detections": [], "signal": 0.0,
                "error": "opencv non disponibile: pip install opencv-python"}
    try:
        out = analyze_image(_fetch_image(url), query=query)
    except Exception as exc:
        return {"detections": [], "signal": 0.0, "error": str(exc)}
    if len(_cache) >= CACHE_MAX:
        _cache.pop(next(iter(_cache)))
    _cache[key] = out
    return out


def analyze_video_frames(source: str, max_frames: int = 8,
                         query: str = "") -> dict:
    """Campiona frame da video locale/URL diretto e aggrega l'analisi."""
    try:
        import cv2
    except ImportError:
        return {"frames": [], "signal": 0.0,
                "error": "opencv non disponibile: pip install opencv-python"}
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        return {"frames": [], "signal": 0.0,
                "error": f"sorgente video non apribile: {source}"}
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    positions = ([int(total * i / max_frames) for i in range(max_frames)]
                 if total > max_frames else list(range(max_frames)))
    frames = []
    for pos in positions:
        if total:
            cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
        ok, frame = cap.read()
        if not ok:
            break
        out = analyze_image(frame, query=query)
        out["frame"] = pos
        out["second"] = round(pos / fps, 2) if fps else None
        frames.append(out)
    cap.release()
    if not frames:
        return {"frames": [], "signal": 0.0, "error": "nessun frame letto"}
    labels: dict[str, float] = {}
    for f in frames:
        for d in f["detections"]:
            labels[d["label"]] = max(labels.get(d["label"], 0.0),
                                     d["confidence"])
    return {
        "frames": frames,
        "labels": [{"label": k, "confidence": v}
                   for k, v in sorted(labels.items(),
                                      key=lambda kv: -kv[1])],
        "signal": round(sum(f["signal"] for f in frames) / len(frames), 3),
        "fps": fps, "total_frames": total,
    }


def enrich_results(results, max_items: int = 10, query: str = "") -> None:
    """Aggiunge segnale visivo completo ai primi risultati (in place)."""
    for r in results[:max_items]:
        if r.thumbnail:
            out = analyze_thumbnail(r.thumbnail, query=query)
            r.vision_signal = out.get("signal", 0.0)
            r.detections = out.get("detections", [])
            if hasattr(r, "vision"):
                r.vision = {k: out.get(k) for k in
                            ("quality", "query_relevance", "labels")}
