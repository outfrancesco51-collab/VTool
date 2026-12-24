"""Local vision training pipeline: person *presence* + generic scene.

Purpose: help search/rank videos ("is a person present?", "indoor /
outdoor / vehicle / nature scene?"). It is NOT biometrics: labels are
generic classes only, the model outputs class probabilities, and there
is no identity embedding, face recognition or person re-identification
anywhere in this module — by design and by label whitelist.

Dataset: user-supplied folder, one subfolder per class
(``person_present/``, ``no_person/``, ``scene_indoor/`` ...), licensed
or own/synthetic images, target 400-600 total. A synthetic generator
(abstract silhouettes/shapes, PIL) is included to smoke-test the whole
pipeline offline — synthetic accuracy says nothing about real photos.

Training: PyTorch small CNN when torch is installed (export ``.pt`` +
metrics JSON); otherwise a NumPy logistic-regression fallback on
downscaled pixels (export ``.npz``). Both share manifest/split code.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path

__all__ = ["ALLOWED_LABELS", "build_manifest", "stratified_split",
           "generate_synthetic_dataset", "train_pipeline", "predict_image"]

# Generic presence/scene labels ONLY. Identity labels are rejected.
ALLOWED_LABELS = {
    "person_present", "no_person", "scene_indoor", "scene_outdoor",
    "scene_vehicle", "scene_nature", "scene_city", "scene_food",
    "scene_animal", "scene_sport", "scene_music", "scene_game",
}
_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def build_manifest(dataset_dir: str | Path) -> dict:
    """Scan class folders; reject non-generic (identity-like) labels."""
    root = Path(dataset_dir)
    classes: dict[str, list[str]] = {}
    rejected = []
    if root.is_dir():
        for sub in sorted(p for p in root.iterdir() if p.is_dir()):
            label = sub.name.strip().lower()
            if label not in ALLOWED_LABELS:
                rejected.append(sub.name)
                continue
            files = sorted(str(p) for p in sub.rglob("*")
                           if p.suffix.lower() in _IMAGE_EXTS)
            if files:
                classes[label] = files
    total = sum(len(v) for v in classes.values())
    warnings = []
    if total < 400:
        warnings.append(f"Dataset piccolo: {total} immagini "
                        "(target 400-600 per un primo training serio).")
    if total > 600:
        warnings.append(f"Dataset grande: {total} immagini "
                        "(ok, training più lungo; valuta bilanciamento).")
    if len(classes) < 2:
        warnings.append("Servono almeno 2 classi generiche "
                        "(es. person_present + no_person).")
    counts = {k: len(v) for k, v in classes.items()}
    if counts and min(counts.values()) < 0.25 * max(counts.values()):
        warnings.append("Classi sbilanciate: la minoritaria è <25% "
                        "della maggioritaria (usa class weights).")
    return {"root": str(root), "classes": classes, "counts": counts,
            "total": total, "rejected_labels": rejected,
            "warnings": warnings,
            "policy": "Solo presenza persona / scena generica. "
                      "Nessuna biometria, nessuna identificazione."}


def stratified_split(manifest: dict, val_ratio: float = 0.2,
                     seed: int = 42) -> dict:
    rng = random.Random(seed)
    train, val = [], []
    for label, files in sorted(manifest["classes"].items()):
        shuffled = list(files)
        rng.shuffle(shuffled)
        n_val = max(1, round(len(shuffled) * val_ratio)) \
            if len(shuffled) > 4 else 0
        val += [{"path": p, "label": label} for p in shuffled[:n_val]]
        train += [{"path": p, "label": label} for p in shuffled[n_val:]]
    rng.shuffle(train)
    rng.shuffle(val)
    return {"train": train, "val": val,
            "labels": sorted(manifest["classes"])}


def generate_synthetic_dataset(out_dir: str | Path, per_class: int = 250,
                               size: int = 96, seed: int = 42) -> dict:
    """Abstract synthetic scenes to smoke-test training (NOT real data).

    person_present: head circle + torso silhouette on a scene backdrop.
    no_person: backdrop + generic objects (rectangles/circles) only.
    """
    from PIL import Image, ImageDraw
    root = Path(out_dir)
    rng = random.Random(seed)
    for label in ("person_present", "no_person"):
        folder = root / label
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            sky = (rng.randint(90, 170), rng.randint(120, 190),
                   rng.randint(170, 235))
            img = Image.new("RGB", (size, size), sky)
            d = ImageDraw.Draw(img)
            horizon = int(size * rng.uniform(0.55, 0.75))
            d.rectangle([0, horizon, size, size],
                        fill=(rng.randint(60, 110), rng.randint(110, 160),
                              rng.randint(60, 100)))
            for _ in range(rng.randint(1, 4)):  # generic objects
                x, y = rng.randint(0, size - 18), rng.randint(
                    horizon - 14, size - 16)
                w, h = rng.randint(8, 20), rng.randint(8, 18)
                color = tuple(rng.randint(40, 220) for _ in range(3))
                (d.ellipse if rng.random() < 0.5 else d.rectangle)(
                    [x, y, x + w, y + h], fill=color)
            if label == "person_present":
                cx = rng.randint(size // 3, 2 * size // 3)
                head_r = rng.randint(6, 9)
                top = rng.randint(size // 4, size // 3)
                body = tuple(rng.randint(20, 90) for _ in range(3))
                d.ellipse([cx - head_r, top, cx + head_r,
                           top + 2 * head_r], fill=(225, 190, 160))
                d.rectangle([cx - head_r - 3, top + 2 * head_r,
                             cx + head_r + 3, size - 4], fill=body)
            img.save(folder / f"{label}_{i:04d}.png")
    manifest = build_manifest(root)
    manifest["synthetic"] = True
    manifest["note"] = ("Dataset SINTETICO astratto: serve a provare la "
                        "pipeline, non misura accuratezza su foto vere.")
    return manifest


def _load_pixels(path: str, size: int = 32):
    import numpy as np
    from PIL import Image
    with Image.open(path) as img:
        arr = np.asarray(img.convert("RGB").resize((size, size)),
                         dtype=np.float32) / 255.0
    return arr


def _train_numpy(split: dict, out: Path, epochs: int = 60,
                 size: int = 32, seed: int = 42) -> dict:
    """Logistic regression fallback (no torch): real training, small."""
    import numpy as np
    labels = split["labels"]
    label_idx = {label: i for i, label in enumerate(labels)}

    def matrix(items):
        x = np.stack([_load_pixels(it["path"], size).ravel()
                      for it in items]) if items else np.zeros(
                          (0, size * size * 3), dtype=np.float32)
        y = np.array([label_idx[it["label"]] for it in items])
        return x, y

    x_train, y_train = matrix(split["train"])
    x_val, y_val = matrix(split["val"])
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 0.01, (x_train.shape[1], len(labels))).astype(
        np.float32)
    b = np.zeros(len(labels), dtype=np.float32)
    # Class weights for imbalance.
    counts = np.bincount(y_train, minlength=len(labels)).astype(np.float32)
    class_w = (len(y_train) / (len(labels) * np.maximum(counts, 1)))
    sample_w = class_w[y_train]
    lr = 0.5
    for _ in range(epochs):
        logits = x_train @ w + b
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        grad = probs
        grad[np.arange(len(y_train)), y_train] -= 1.0
        grad *= (sample_w / sample_w.sum())[:, None]
        w -= lr * (x_train.T @ grad + 1e-4 * w)
        b -= lr * grad.sum(axis=0)

    def accuracy(x, y):
        if not len(y):
            return None
        return float((np.argmax(x @ w + b, axis=1) == y).mean())

    model_path = out / "vision_presence.npz"
    np.savez_compressed(model_path, weights=w, bias=b,
                        labels=np.array(labels), size=size)
    return {"backend": "numpy-logreg", "model_path": str(model_path),
            "train_accuracy": accuracy(x_train, y_train),
            "val_accuracy": accuracy(x_val, y_val)}


def _train_torch(split: dict, out: Path, epochs: int = 12,
                 size: int = 96, seed: int = 42) -> dict:
    import torch
    from torch import nn
    torch.manual_seed(seed)
    labels = split["labels"]
    label_idx = {label: i for i, label in enumerate(labels)}
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def tensors(items):
        x = torch.stack([torch.from_numpy(
            _load_pixels(it["path"], size)).permute(2, 0, 1)
            for it in items])
        y = torch.tensor([label_idx[it["label"]] for it in items])
        return x, y

    x_train, y_train = tensors(split["train"])
    x_val, y_val = tensors(split["val"]) if split["val"] else (None, None)
    model = nn.Sequential(
        nn.Conv2d(3, 24, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(24, 48, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(48, 64, 3, padding=1), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        nn.Dropout(0.25), nn.Linear(64, len(labels))).to(device)
    counts = torch.bincount(y_train, minlength=len(labels)).float()
    class_w = (len(y_train) / (len(labels) * counts.clamp(min=1))).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3,
                            weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss(weight=class_w)
    x_train, y_train = x_train.to(device), y_train.to(device)
    batch = 32
    for _ in range(epochs):
        perm = torch.randperm(len(y_train), device=device)
        model.train()
        for i in range(0, len(y_train), batch):
            idx = perm[i:i + batch]
            # Light augmentation: horizontal flip.
            xb = torch.flip(x_train[idx], dims=[3]) \
                if torch.rand(()) < 0.5 else x_train[idx]
            opt.zero_grad()
            loss = loss_fn(model(xb), y_train[idx])
            loss.backward()
            opt.step()

    def accuracy(x, y):
        if x is None or not len(y):
            return None
        model.eval()
        with torch.no_grad():
            pred = model(x.to(device)).argmax(dim=1).cpu()
        return float((pred == y).float().mean())

    model_path = out / "vision_presence.pt"
    torch.save({"state_dict": model.state_dict(), "labels": labels,
                "size": size, "arch": "vtool-presence-cnn-v1",
                "policy": "presence/scene only, no identity"},
               model_path)
    return {"backend": f"pytorch-cnn ({device})",
            "model_path": str(model_path),
            "train_accuracy": accuracy(x_train.cpu(), y_train.cpu()),
            "val_accuracy": accuracy(x_val, y_val)}


def train_pipeline(dataset_dir: str | Path, out_dir: str | Path,
                   epochs: int | None = None, seed: int = 42) -> dict:
    """Manifest -> stratified split -> train (torch .pt or numpy .npz)."""
    manifest = build_manifest(dataset_dir)
    if len(manifest["classes"]) < 2 or manifest["total"] < 8:
        return {"ok": False, "manifest": manifest,
                "error": "Dataset insufficiente: servono >=2 classi "
                         "generiche e >=8 immagini (target 400-600)."}
    split = stratified_split(manifest, seed=seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    try:
        import torch  # noqa: F401
        result = _train_torch(split, out, epochs=epochs or 12, seed=seed)
    except ImportError:
        result = _train_numpy(split, out, epochs=epochs or 60, seed=seed)
    report = {"ok": True, "labels": split["labels"],
              "counts": manifest["counts"], "total": manifest["total"],
              "train_n": len(split["train"]), "val_n": len(split["val"]),
              "warnings": manifest["warnings"],
              "rejected_labels": manifest["rejected_labels"],
              "dataset_sha": hashlib.sha256(json.dumps(
                  manifest["counts"], sort_keys=True).encode()
              ).hexdigest()[:16],
              **result,
              "policy": manifest["policy"]}
    (out / "vision_presence.metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def predict_image(model_path: str | Path, image_path: str | Path) -> dict:
    """Class probabilities for one image (presence/scene only)."""
    path = Path(model_path)
    if path.suffix == ".npz":
        import numpy as np
        data = np.load(path, allow_pickle=False)
        labels = [str(x) for x in data["labels"]]
        x = _load_pixels(str(image_path), int(data["size"])).ravel()
        logits = x @ data["weights"] + data["bias"]
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        return {"backend": "numpy-logreg",
                "probabilities": {label: round(float(p), 4)
                                  for label, p in zip(labels, probs)},
                "top": labels[int(np.argmax(probs))]}
    if path.suffix == ".pt":
        try:
            import torch
            from torch import nn
        except ImportError:
            return {"ok": False,
                    "error": "Modello .pt: installa torch per usarlo, "
                             "oppure riaddestra col fallback numpy."}
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        labels = ckpt["labels"]
        model = nn.Sequential(
            nn.Conv2d(3, 24, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(24, 48, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(48, 64, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Dropout(0.25), nn.Linear(64, len(labels)))
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        x = torch.from_numpy(_load_pixels(
            str(image_path), int(ckpt["size"]))).permute(2, 0, 1)[None]
        with torch.no_grad():
            probs = torch.softmax(model(x), dim=1)[0].tolist()
        return {"backend": "pytorch-cnn",
                "probabilities": {label: round(float(p), 4)
                                  for label, p in zip(labels, probs)},
                "top": labels[max(range(len(probs)),
                                  key=lambda i: probs[i])]}
    return {"ok": False, "error": f"Formato modello non supportato: {path}"}
