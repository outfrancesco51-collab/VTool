#!/usr/bin/env python3
"""Train the lightweight pretrained music-reco head (offline, synthetic).

Generates synthetic listening sessions over the seed metadata catalog:
each session has a taste (language+genre+energy band), liked tracks
match it, skipped tracks don't. A linear head over hashing embeddings
is trained with logistic loss and exported to
``vtool/data/music_reco_weights.json`` (128 floats — tiny, committable).

This is a cold-start prior, not a claim about real listeners: real
personalisation comes from the user's own library + online feedback.
No copyrighted audio/text is involved, only metadata schema entries.
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vtool.music_reco import _DIM, embed_track, seed_catalog  # noqa: E402


def main(sessions: int = 4000, epochs: int = 30, seed: int = 42) -> dict:
    rng = random.Random(seed)
    catalog = seed_catalog(per_language=40, seed=seed)
    embeddings = {t["id"]: embed_track(t) for t in catalog}
    samples: list[tuple[list[float], float]] = []
    languages = sorted({t["language"] for t in catalog})
    for _ in range(sessions):
        lang = rng.choice(languages)
        energy_band = rng.random()
        pool = [t for t in catalog if t["language"] == lang]
        liked = [t for t in pool
                 if abs(t["energy"] - energy_band) < 0.3
                 and t["valence"] > 0.35]
        skipped = [t for t in catalog
                   if t["language"] != lang or t["energy"] < 0.2]
        for track in rng.sample(liked, min(3, len(liked))):
            samples.append((embeddings[track["id"]], 1.0))
        for track in rng.sample(skipped, min(3, len(skipped))):
            samples.append((embeddings[track["id"]], 0.0))
    head = [0.0] * _DIM
    bias = 0.0
    lr = 0.35
    for _epoch in range(epochs):
        rng.shuffle(samples)
        for emb, label in samples:
            logit = sum(h * e for h, e in zip(head, emb)) + bias
            prob = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit))))
            grad = prob - label
            for i in range(_DIM):
                head[i] -= lr * (grad * emb[i] + 1e-4 * head[i]) / 32
            bias -= lr * grad / 32
    correct = 0
    for emb, label in samples:
        logit = sum(h * e for h, e in zip(head, emb)) + bias
        prob = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit))))
        correct += int((prob > 0.5) == bool(label))
    out = {"head": [round(h, 6) for h in head], "bias": round(bias, 6),
           "dim": _DIM, "sessions": sessions, "samples": len(samples),
           "synthetic_accuracy": round(correct / max(1, len(samples)), 4),
           "note": "Pretrained cold-start prior on synthetic sessions "
                   "over metadata schema catalog; personalisation from "
                   "user library + online feedback."}
    dest = Path(__file__).resolve().parent.parent / "vtool" / "data" \
        / "music_reco_weights.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {dest} samples={len(samples)} "
          f"synthetic_accuracy={out['synthetic_accuracy']}")
    return out


if __name__ == "__main__":
    main()
