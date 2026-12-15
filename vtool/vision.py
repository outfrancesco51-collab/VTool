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
    req = urllib.request.Request(url, headers={"User-Agent": "VTool/0.3"})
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
            # Scena/volti: segnale aggiuntivo se OpenCV disponibile.
            try:
                scene = analyze_scene(_fetch_image(r.thumbnail),
                                      query=query)
                if hasattr(r, "scene"):
                    r.scene = {k: scene.get(k) for k in
                               ("face_count", "description",
                                "context_objects", "nota")}
                r.vision_signal = max(r.vision_signal,
                                      scene.get("signal", 0.0))
                if scene.get("detections"):
                    r.detections = scene["detections"]
            except Exception:
                pass


# ----------------------------------------------------------------------
# Volti e scena (v0.3): presenza e contesto, MAI identita
# ----------------------------------------------------------------------
# Se viene rilevata una faccia la isoliamo come regione e la usiamo
# come ancora per capire la scena: oggetti attorno alla persona,
# contesto (laptop, tazza, auto...), descrizione testuale. Non viene
# mai estratta alcuna impronta biometrica ne riconosciuta la persona:
# solo "c'e una persona" + "cosa c'e intorno". Opzionalmente le facce
# possono essere sfocate (privacy) prima di qualsiasi salvataggio.
_FACE_CASCADE = None

# Etichette COCO -> italiano per la descrizione della scena.
COCO_IT = {
    "person": "persona", "car": "auto", "truck": "camion", "bus": "bus",
    "motorcycle": "moto", "bicycle": "bicicletta", "train": "treno",
    "airplane": "aereo", "boat": "barca", "dog": "cane", "cat": "gatto",
    "laptop": "laptop", "cell phone": "telefono", "tv": "tv",
    "chair": "sedia", "dining table": "tavolo", "cup": "tazza",
    "bottle": "bottiglia", "book": "libro", "keyboard": "tastiera",
    "mouse": "mouse", "remote": "telecomando", "backpack": "zaino",
    "handbag": "borsa", "umbrella": "ombrello", "bench": "panchina",
    "traffic light": "semaforo", "stop sign": "segnale di stop",
}


def _face_cascade():
    global _FACE_CASCADE
    if _FACE_CASCADE is not None:
        return _FACE_CASCADE
    try:
        import cv2
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        cascade = cv2.CascadeClassifier(path)
        _FACE_CASCADE = cascade if not cascade.empty() else False
    except Exception:
        _FACE_CASCADE = False
    return _FACE_CASCADE


def detect_faces(img) -> list[dict]:
    """Rileva facce (Haar cascade OpenCV). Solo presenza/posizione.

    Restituisce box normalizzate con area e centro. Nessuna
    identificazione, nessun template biometrico.
    """
    cascade = _face_cascade()
    if not cascade:
        return []
    import cv2
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    boxes = cascade.detectMultiScale(gray, scaleFactor=1.1,
                                     minNeighbors=5, minSize=(24, 24))
    faces = []
    for x, y, fw, fh in boxes:
        faces.append({
            "x1": round(float(x) / w, 4), "y1": round(float(y) / h, 4),
            "x2": round(float(x + fw) / w, 4),
            "y2": round(float(y + fh) / h, 4),
            "area": round(float(fw * fh) / (w * h), 4),
            "center": [round((x + fw / 2) / w, 3),
                       round((y + fh / 2) / h, 3)],
        })
    return sorted(faces, key=lambda f: -f["area"])


def isolate_face(img, face: dict, margin: float = 1.2):
    """Crop espanso attorno alla faccia (contesto della persona).

    Restituisce (crop, box_pixel) oppure (None, None). Il crop serve
    a YOLOv5 per rilevare gli oggetti vicini alla persona.
    """
    h, w = img.shape[:2]
    fw = (face["x2"] - face["x1"]) * w
    fh = (face["y2"] - face["y1"]) * h
    cx, cy = face["center"][0] * w, face["center"][1] * h
    half_w, half_h = fw * (0.5 + margin), fh * (0.5 + margin)
    x1 = max(0, int(cx - half_w)); x2 = min(w, int(cx + half_w))
    y1 = max(0, int(cy - half_h)); y2 = min(h, int(cy + half_h))
    if x2 - x1 < 16 or y2 - y1 < 16:
        return None, None
    return img[y1:y2, x1:x2], (x1, y1, x2, y2)


def blur_faces(img, faces: list[dict]):
    """Copia con facce sfocate (privacy) — mai salvata di default."""
    import cv2
    out = img.copy()
    h, w = img.shape[:2]
    for f in faces:
        x1, y1 = int(f["x1"] * w), int(f["y1"] * h)
        x2, y2 = int(f["x2"] * w), int(f["y2"] * h)
        roi = out[y1:y2, x1:x2]
        if roi.size:
            k = max(5, (x2 - x1) // 3) | 1
            out[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)
    return out


def _center_distance(a: dict, b: dict) -> float:
    ax, ay = (a["x1"] + a["x2"]) / 2, (a["y1"] + a["y2"]) / 2
    bx = b.get("center", [(b["x1"] + b["x2"]) / 2,
                          (b["y1"] + b["y2"]) / 2])[0]
    by = b.get("center", [(b["x1"] + b["x2"]) / 2,
                          (b["y1"] + b["y2"]) / 2])[1]
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


def describe_scene(detections: list[dict], faces: list[dict]) -> str:
    """Descrizione testuale della scena (funzione pura, testabile).

    Es: "persona in primo piano con laptop e tazza; sullo sfondo: sedia".
    Solo classi generiche: mai chi e la persona.
    """
    labels: dict[str, float] = {}
    for d in detections:
        labels[d["label"]] = max(labels.get(d["label"], 0.0),
                                 d["confidence"])
    objects = [COCO_IT.get(k, k) for k, _ in
               sorted(labels.items(), key=lambda kv: -kv[1])
               if k != "person"]
    people = len(faces) or (1 if "person" in labels else 0)
    if people == 0 and not objects:
        return "scena senza persone ne oggetti riconosciuti"
    if people == 1:
        head = "una persona"
        if faces and faces[0].get("area", 0) >= 0.08:
            head += " in primo piano"
    elif people > 1:
        head = f"{people} persone"
    else:
        head = "nessuna persona"
    if objects:
        near, far = objects[:3], objects[3:6]
        text = f"{head} con {', '.join(near)}"
        if far:
            text += f"; sullo sfondo: {', '.join(far)}"
        return text
    return head + ", nessun oggetto riconosciuto intorno"


def analyze_scene(img, query: str = "", privacy_blur: bool = False) -> dict:
    """Scena completa: facce isolate + YOLO su frame e crop persona.

    La faccia piu grande fa da ancora: YOLOv5 gira sull'intera
    immagine e sul crop espanso attorno alla persona, gli oggetti
    vicini al volto diventano segnali di contesto per il ranking.
    """
    faces = detect_faces(img)
    base = analyze_image(img, query=query)
    detections = list(base["detections"])
    context_objects: list[dict] = []
    model = _load_model()
    if faces and model is not None:
        crop, _box = isolate_face(img, faces[0])
        if crop is not None and crop.size:
            enhanced = _enhance_clahe(_letterbox(crop, 640))
            rgb = enhanced[:, :, ::-1]
            crop_dets = _nms(_detect(model, rgb, 640)
                             + _detect(model, rgb, 320))
            for d in crop_dets:
                d = dict(d, source="crop_persona")
                context_objects.append(d)
            detections = _nms(detections + crop_dets)
    if faces:
        for d in detections:
            d["distanza_faccia"] = round(_center_distance(d, faces[0]), 3)
        context_objects = sorted(
            [d for d in detections if d["label"] != "person"],
            key=lambda d: d.get("distanza_faccia", 9))[:6]
    description = describe_scene(detections, faces)
    face_signal = min(1.0, 0.5 * min(1.0, len(faces) / 2)
                      + (0.5 if faces and faces[0]["area"] >= 0.05 else 0.0))
    context_signal = min(1.0, sum(d["confidence"]
                                  for d in context_objects) / 2.0)
    scene_signal = round(min(1.0, 0.5 * base["signal"]
                             + 0.25 * face_signal
                             + 0.25 * context_signal), 3)
    return {
        "faces": faces, "face_count": len(faces),
        "privacy_blur": bool(privacy_blur and faces),
        "detections": detections,
        "context_objects": context_objects,
        "description": description,
        "quality": base["quality"],
        "query_relevance": base["query_relevance"],
        "signal": scene_signal,
        "yolo": base["yolo"],
        "nota": "solo presenza/contesto, nessuna identificazione",
    }


def analyze_scene_source(source: str, query: str = "",
                         privacy_blur: bool = False) -> dict:
    """Scena da URL thumbnail, immagine locale o video locale/URL."""
    try:
        import cv2  # noqa: F401
    except ImportError:
        return {"error": "opencv non disponibile: pip install opencv-python",
                "signal": 0.0, "description": ""}
    lower = source.lower().split("?")[0]
    try:
        if lower.endswith((".mp4", ".webm", ".mkv", ".mov", ".avi")):
            frames = analyze_video_frames(source, query=query)
            if frames.get("error"):
                return frames
            best = max(frames["frames"], key=lambda f: f["signal"],
                       default={})
            return {"description": describe_scene(
                        [{"label": l["label"],
                          "confidence": l["confidence"]}
                         for l in frames.get("labels", [])], []),
                    "labels": frames.get("labels", []),
                    "frames": len(frames["frames"]),
                    "signal": frames["signal"],
                    "best_frame": best.get("frame")}
        img = (_fetch_image(source) if source.startswith("http")
               else __import__("cv2").imread(source))
        if img is None:
            return {"error": f"sorgente non leggibile: {source}",
                    "signal": 0.0, "description": ""}
        return analyze_scene(img, query=query, privacy_blur=privacy_blur)
    except Exception as exc:
        return {"error": str(exc), "signal": 0.0, "description": ""}
