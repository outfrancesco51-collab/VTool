"""Vision Pro di VTool: YOLO large configurabile, OpenCV al massimo,
tracking multi-oggetto stile OpenTrack (SORT/ByteTrack-like).

Regole ferree:
- Solo classi generiche COCO (person, car, dog...). MAI riconoscimento
  facciale, mai identificazione di persone: i track ID sono anonimi e
  valgono solo dentro il video analizzato.
- Nessun download automatico di pesi: YOLO gira solo con pesi locali
  configurati (VTOOL_YOLO_WEIGHTS) o backend ultralytics gia' presente
  con VTOOL_YOLO_ALLOW_DOWNLOAD=1 esplicito dell'utente.
- OpenCV opzionale: senza cv2/numpy, fallback puro Python per tracker
  e statistiche base (dichiarato nel report).
"""
from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

# Catalogo YOLO large/extra-large configurabili (nomi ultralytics).
YOLO_CATALOG = {
    "yolo11l": {"params_m": 25.3, "input": 640, "tier": "large",
                "note": "equilibrio velocita/precisione, 6-8GB VRAM"},
    "yolo11x": {"params_m": 56.9, "input": 640, "tier": "xlarge",
                "note": "massima precisione, GPU consigliata"},
    "yolov8l": {"params_m": 43.7, "input": 640, "tier": "large",
                "note": "classico stabile"},
    "yolov8x": {"params_m": 68.2, "input": 640, "tier": "xlarge",
                "note": "classico extra-large"},
    "yolov5l": {"params_m": 46.5, "input": 640, "tier": "large",
                "note": "via torch.hub ultralytics/yolov5"},
    "yolov5x": {"params_m": 86.7, "input": 640, "tier": "xlarge",
                "note": "via torch.hub ultralytics/yolov5"},
    "yolo11m": {"params_m": 20.1, "input": 640, "tier": "medium",
                "note": "fallback leggero CPU/GPU piccola"},
}
COCO_GENERIC = ("person", "bicycle", "car", "motorcycle", "bus", "truck",
                "dog", "cat", "bird", "chair", "bottle", "laptop",
                "cell phone", "book", "clock", "umbrella", "handbag")


@dataclass
class YoloConfig:
    model: str = field(default_factory=lambda: os.environ.get(
        "VTOOL_YOLO_MODEL", "yolo11l"))
    weights: str = field(default_factory=lambda: os.environ.get(
        "VTOOL_YOLO_WEIGHTS", ""))
    conf: float = 0.35
    iou: float = 0.45
    imgsz: int = 640
    device: str = field(default_factory=lambda: os.environ.get(
        "VTOOL_YOLO_DEVICE", "auto"))
    allow_download: bool = field(default_factory=lambda:
                                 os.environ.get(
                                     "VTOOL_YOLO_ALLOW_DOWNLOAD") == "1")
    classes: tuple = ()          # vuoto = tutte le classi generiche
    max_det: int = 300

    def validate(self) -> "YoloConfig":
        self.conf = max(0.01, min(0.99, float(self.conf)))
        self.iou = max(0.05, min(0.95, float(self.iou)))
        self.imgsz = max(320, min(1920, int(self.imgsz)))
        self.max_det = max(1, min(1000, int(self.max_det)))
        return self

    def plan(self) -> dict:
        spec = YOLO_CATALOG.get(self.model, {})
        weights_ok = bool(self.weights
                          and Path(self.weights).expanduser().exists())
        return {"model": self.model, "spec": spec,
                "weights": self.weights or None,
                "weights_local": weights_ok,
                "allow_download": self.allow_download,
                "ready": weights_ok or self.allow_download,
                "conf": self.conf, "iou": self.iou, "imgsz": self.imgsz,
                "device": self.device,
                "privacy": "classi generiche, no identificazione persone",
                "hint": None if (weights_ok or self.allow_download)
                else "imposta VTOOL_YOLO_WEIGHTS=/path/pesi.pt oppure "
                     "VTOOL_YOLO_ALLOW_DOWNLOAD=1"}


def vision_status() -> dict:
    status = {"opencv": False, "numpy": False, "ultralytics": False,
              "torch": False}
    for mod, key in (("cv2", "opencv"), ("numpy", "numpy"),
                     ("ultralytics", "ultralytics"), ("torch", "torch")):
        try:
            __import__(mod)
            status[key] = True
        except Exception:
            pass
    status["yolo"] = YoloConfig().validate().plan()
    return status


def detect_yolo(image_path: str, cfg: YoloConfig | None = None) -> dict:
    """Detection YOLO large via ultralytics se disponibile/configurato."""
    cfg = (cfg or YoloConfig()).validate()
    plan = cfg.plan()
    if not plan["ready"]:
        return {"ok": False, "error": "pesi YOLO non configurati",
                "plan": plan}
    try:
        from ultralytics import YOLO
    except Exception as exc:
        return {"ok": False, "error": f"ultralytics assente: {exc}",
                "plan": plan,
                "hint": "pip install ultralytics (opzionale, pesante)"}
    source = cfg.weights or f"{cfg.model}.pt"
    model = YOLO(source)
    results = model.predict(image_path, conf=cfg.conf, iou=cfg.iou,
                            imgsz=cfg.imgsz, max_det=cfg.max_det,
                            device=None if cfg.device == "auto"
                            else cfg.device, verbose=False)
    dets = []
    for r in results:
        names = r.names or {}
        for box in r.boxes:
            cls = names.get(int(box.cls[0]), str(int(box.cls[0])))
            if cfg.classes and cls not in cfg.classes:
                continue
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
            dets.append({"class": cls, "conf": float(box.conf[0]),
                         "bbox": [x1, y1, x2, y2]})
    return {"ok": True, "model": cfg.model, "detections": dets,
            "count": len(dets)}


# ---------------------------------------------------------------- OpenCV
def opencv_pipeline(image_path: str) -> dict:
    """Analisi OpenCV spinta: qualita, bordi, contorni, colori, motion-ready."""
    try:
        import cv2
        import numpy as np
    except Exception as exc:
        return {"ok": False, "error": f"OpenCV/numpy assenti: {exc}",
                "hint": "pip install opencv-python numpy (opzionale)"}
    img = cv2.imread(str(image_path))
    if img is None:
        return {"ok": False, "error": f"immagine non leggibile: {image_path}"}
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    edges = cv2.Canny(gray, 60, 160)
    edge_ratio = float((edges > 0).mean())
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    big = sorted((cv2.contourArea(c) for c in contours), reverse=True)[:10]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(lab[:, :, 0])
    orb = cv2.ORB_create(nfeatures=1000)
    keypoints = orb.detect(gray, None)
    small = cv2.resize(img, (64, 64)).reshape(-1, 3).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, _, centers = cv2.kmeans(small, 5, None, criteria, 1,
                               cv2.KMEANS_PP_CENTERS)
    palette = ["#%02x%02x%02x" % (int(c[2]), int(c[1]), int(c[0]))
               for c in centers]
    return {"ok": True, "width": w, "height": h,
            "sharpness_laplacian_var": round(blur_var, 1),
            "blurry": blur_var < 80,
            "brightness": round(float(gray.mean()), 1),
            "contrast_std": round(float(gray.std()), 1),
            "edge_ratio": round(edge_ratio, 4),
            "contours": len(contours),
            "largest_contour_areas": [round(a, 1) for a in big],
            "orb_keypoints": len(keypoints),
            "saturation_mean": round(float(hsv[:, :, 1].mean()), 1),
            "palette_bgr_kmeans": palette,
            "clahe_gain": round(float(enhanced.std() - gray.std()), 2)}


def motion_between(frame_a: str, frame_b: str) -> dict:
    """Movimento tra due frame: diff, optical flow medio (Farneback)."""
    try:
        import cv2
        import numpy as np
    except Exception as exc:
        return {"ok": False, "error": f"OpenCV assente: {exc}"}
    a, b = cv2.imread(str(frame_a), 0), cv2.imread(str(frame_b), 0)
    if a is None or b is None:
        return {"ok": False, "error": "frame non leggibili"}
    if a.shape != b.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]))
    diff = cv2.absdiff(a, b)
    flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5,
                                        1.2, 0)
    mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
    return {"ok": True, "diff_mean": round(float(diff.mean()), 2),
            "changed_ratio": round(float((diff > 25).mean()), 4),
            "flow_mean_px": round(float(mag.mean()), 3),
            "flow_max_px": round(float(mag.max()), 2)}


# ------------------------------------------------- Tracker stile OpenTrack
def _iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area = lambda r: max(0.0, r[2] - r[0]) * max(0.0, r[3] - r[1])
    union = area(a) + area(b) - inter
    return inter / union if union else 0.0


@dataclass
class Track:
    """Traccia anonima: id locale al video, classe generica, storia."""
    id: int
    cls: str
    bbox: list
    conf: float = 0.0
    age: int = 0
    hits: int = 1
    missed: int = 0
    velocity: list = field(default_factory=lambda: [0.0, 0.0])
    history: list = field(default_factory=list)

    def predict(self):
        cx = (self.bbox[0] + self.bbox[2]) / 2 + self.velocity[0]
        cy = (self.bbox[1] + self.bbox[3]) / 2 + self.velocity[1]
        w, h = self.bbox[2] - self.bbox[0], self.bbox[3] - self.bbox[1]
        return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]

    def update(self, bbox, conf, frame_idx):
        old_cx = (self.bbox[0] + self.bbox[2]) / 2
        old_cy = (self.bbox[1] + self.bbox[3]) / 2
        new_cx = (bbox[0] + bbox[2]) / 2
        new_cy = (bbox[1] + bbox[3]) / 2
        # velocita' smorzata (Kalman-lite a guadagno fisso)
        self.velocity[0] = 0.6 * self.velocity[0] + 0.4 * (new_cx - old_cx)
        self.velocity[1] = 0.6 * self.velocity[1] + 0.4 * (new_cy - old_cy)
        self.bbox, self.conf = list(bbox), conf
        self.hits += 1
        self.missed = 0
        self.history.append({"frame": frame_idx, "bbox": list(bbox),
                             "conf": conf})

    def to_dict(self):
        d = asdict(self)
        d["speed_px_frame"] = round(math.hypot(*self.velocity), 2)
        return d


class MultiObjectTracker:
    """SORT/ByteTrack-like: associazione IoU greedy in due stadi
    (detection forti, poi deboli), nascita/morte tracce, predizione
    velocita'. Oggetti generici, nessuna identita' personale."""

    def __init__(self, iou_threshold: float = 0.3, max_missed: int = 30,
                 min_hits: int = 2, high_conf: float = 0.5):
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self.min_hits = min_hits
        self.high_conf = high_conf
        self.tracks: list[Track] = []
        self.finished: list[Track] = []
        self._next_id = 1
        self.frame_idx = 0

    def _associate(self, dets, tracks):
        pairs = []
        for ti, tr in enumerate(tracks):
            pred = tr.predict()
            for di, d in enumerate(dets):
                if d.get("class", "?") != tr.cls:
                    continue
                score = _iou(pred, d["bbox"])
                if score >= self.iou_threshold:
                    pairs.append((score, ti, di))
        pairs.sort(reverse=True)
        used_t, used_d, matches = set(), set(), []
        for score, ti, di in pairs:
            if ti not in used_t and di not in used_d:
                used_t.add(ti); used_d.add(di)
                matches.append((tracks[ti], dets[di]))
        return matches, used_d

    def update(self, detections: list[dict]) -> list[dict]:
        self.frame_idx += 1
        for tr in self.tracks:
            tr.age += 1
        strong = [d for d in detections
                  if float(d.get("conf", 0)) >= self.high_conf]
        weak = [d for d in detections
                if float(d.get("conf", 0)) < self.high_conf]
        matched_ids = set()
        # Stadio 1: detection forti. Stadio 2 (ByteTrack): deboli sulle
        # tracce rimaste, per non perdere oggetti occlusi/sfocati.
        remaining = list(self.tracks)
        for stage in (strong, weak):
            if not stage or not remaining:
                continue
            matches, used = self._associate(stage, remaining)
            for tr, d in matches:
                tr.update(d["bbox"], float(d.get("conf", 0)),
                          self.frame_idx)
                matched_ids.add(tr.id)
            remaining = [t for t in remaining if t.id not in matched_ids]
            if stage is strong:
                strong = [d for i, d in enumerate(strong) if i not in used]
        for tr in self.tracks:
            if tr.id not in matched_ids:
                tr.missed += 1
                tr.bbox = tr.predict()
        for d in strong:  # nascite solo da detection forti
            tr = Track(id=self._next_id, cls=d.get("class", "?"),
                       bbox=list(d["bbox"]),
                       conf=float(d.get("conf", 0)))
            tr.history.append({"frame": self.frame_idx,
                               "bbox": list(d["bbox"]),
                               "conf": tr.conf})
            self._next_id += 1
            self.tracks.append(tr)
        alive = []
        for tr in self.tracks:
            if tr.missed > self.max_missed:
                if tr.hits >= self.min_hits:
                    self.finished.append(tr)
            else:
                alive.append(tr)
        self.tracks = alive
        return [t.to_dict() for t in self.tracks
                if t.hits >= self.min_hits and t.missed == 0]

    def summary(self) -> dict:
        all_tracks = self.tracks + self.finished
        by_class: dict[str, int] = {}
        for t in all_tracks:
            by_class[t.cls] = by_class.get(t.cls, 0) + 1
        return {"frames": self.frame_idx,
                "tracks_total": len(all_tracks),
                "tracks_active": len(self.tracks),
                "by_class": by_class,
                "tracks": [t.to_dict() for t in all_tracks],
                "privacy": "track ID anonimi locali al video, "
                           "classi generiche, no identificazione"}


def track_detections(frames: list[list[dict]], **kwargs) -> dict:
    """Tracking offline su detection per-frame gia' calcolate."""
    tracker = MultiObjectTracker(**kwargs)
    per_frame = [tracker.update(dets) for dets in frames]
    out = tracker.summary()
    out["per_frame_active"] = [len(f) for f in per_frame]
    return out


__all__ = ["YOLO_CATALOG", "YoloConfig", "vision_status", "detect_yolo",
           "opencv_pipeline", "motion_between", "Track",
           "MultiObjectTracker", "track_detections"]
