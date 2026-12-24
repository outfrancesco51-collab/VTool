"""Lightweight music recommendation over metadata embeddings.

Catalog = metadata schema only (no copyrighted audio, no scraped
lyrics): hundreds of seed entries across IT/FR/ES/AR/RU/UK/EN/DE/PT/
JA/KO with genre, BPM, key, energy, valence, danceability, era.
Titles/artists in the seed catalog are fictional placeholders showing
the schema — replace/extend with the user's own library metadata
(``catalog_from_library``) for real recommendations.

Model: hashing embedding of metadata tokens + numeric audio-features,
content-based cosine to a taste profile built from liked tracks, plus
a small **pretrained** linear head (``vtool/data/music_reco_weights.json``,
trained offline on synthetic listening sessions by
``scripts/train_music_reco.py``) and RL-style online updates from
play/skip feedback. Optional local Qwen (``local_llm.chat``) can
explain a recommendation in words; offline it uses a template.
Offline listening stays on user-owned/licensed files only.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path

__all__ = ["CATALOG_SCHEMA", "seed_catalog", "catalog_from_library",
           "embed_track", "MusicRecommender", "explain_recommendation"]

CATALOG_SCHEMA = {
    "id": "str", "title": "str", "artist": "str", "language": "ISO 639-1",
    "genre": "str", "bpm": "int", "key": "str (e.g. Am, C#)",
    "energy": "0..1", "valence": "0..1", "danceability": "0..1",
    "acousticness": "0..1", "year": "int", "duration_s": "int",
    "source": "seed-schema | user-library",
    "note": "Metadati soltanto: nessun audio, nessun testo copyrighted.",
}

_LANG_GENRES = {
    "it": ["pop italiano", "trap italiana", "cantautorato", "phonk",
           "indie italiano", "rap italiano"],
    "fr": ["chanson", "rap français", "électro", "pop française"],
    "es": ["reguetón", "pop latino", "flamenco fusión", "indie español"],
    "ar": ["arabic pop", "mahraganat", "tarab moderno", "arabic trap"],
    "ru": ["russian pop", "russian rap", "phonk ru", "indie ru"],
    "uk": ["ukrainian pop", "ukrainian indie", "ukr trap", "folk moderno"],
    "en": ["pop", "hip-hop", "rock", "electronic", "r&b", "lo-fi"],
    "de": ["deutschrap", "schlager pop", "techno", "indie de"],
    "pt": ["funk carioca", "mpb", "pop português", "sertanejo pop"],
    "ja": ["j-pop", "city pop", "anime opening", "j-rock"],
    "ko": ["k-pop", "k-r&b", "k-hip-hop", "k-indie"],
}
_TITLE_WORDS = ["Notte", "Luna", "Cuore", "Strada", "Vento", "Neon",
                "Estate", "Ombre", "Luce", "Mare", "Città", "Sogno",
                "Fiamma", "Silenzio", "Ritmo", "Alba", "Pioggia",
                "Stelle", "Fuoco", "Aria"]
_KEYS = ["C", "G", "D", "A", "E", "F", "Am", "Em", "Bm", "Dm", "Gm",
         "C#m", "F#m"]


def seed_catalog(per_language: int = 40, seed: int = 42) -> list[dict]:
    """Deterministic fictional-metadata catalog (schema demonstration)."""
    rng = random.Random(seed)
    catalog = []
    for lang, genres in _LANG_GENRES.items():
        for i in range(per_language):
            genre = genres[i % len(genres)]
            catalog.append({
                "id": f"seed-{lang}-{i:03d}",
                "title": f"{rng.choice(_TITLE_WORDS)} "
                         f"{rng.choice(_TITLE_WORDS)} {i + 1}",
                "artist": f"Artista {lang.upper()} {i % 12 + 1} (schema)",
                "language": lang, "genre": genre,
                "bpm": rng.randint(72, 160), "key": rng.choice(_KEYS),
                "energy": round(rng.random(), 3),
                "valence": round(rng.random(), 3),
                "danceability": round(rng.random(), 3),
                "acousticness": round(rng.random(), 3),
                "year": rng.randint(1998, 2026),
                "duration_s": rng.randint(140, 320),
                "source": "seed-schema"})
    return catalog


def catalog_from_library(tracks: list[dict]) -> list[dict]:
    """Map user library tracks (music_player) into catalog schema."""
    out = []
    for t in tracks or []:
        out.append({"id": str(t.get("id") or t.get("path") or ""),
                    "title": t.get("title") or "", "artist":
                    t.get("artist") or "", "language": t.get("language")
                    or "und", "genre": t.get("genre") or "library",
                    "bpm": int(t.get("bpm") or 0), "key": t.get("key")
                    or "", "energy": float(t.get("energy") or 0.5),
                    "valence": float(t.get("valence") or 0.5),
                    "danceability": float(t.get("danceability") or 0.5),
                    "acousticness": float(t.get("acousticness") or 0.5),
                    "year": int(t.get("year") or 0),
                    "duration_s": int(t.get("duration_s") or 0),
                    "path": t.get("path") or "", "source": "user-library"})
    return out


_DIM = 128


def embed_track(track: dict) -> list[float]:
    """Hashing embedding of metadata + scaled numeric features."""
    vec = [0.0] * _DIM
    tokens = []
    for field in ("genre", "language", "key", "artist"):
        tokens += str(track.get(field) or "").lower().split()
    tokens.append(f"era{int(track.get('year') or 0) // 10 * 10}")
    for token in tokens:
        digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % (_DIM - 8)
        sign = 1.0 if digest[4] % 2 else -1.0
        vec[idx] += sign
    numeric = [float(track.get("energy") or 0.5),
               float(track.get("valence") or 0.5),
               float(track.get("danceability") or 0.5),
               float(track.get("acousticness") or 0.5),
               min(1.0, float(track.get("bpm") or 0) / 180.0),
               min(1.0, float(track.get("duration_s") or 0) / 360.0),
               1.0, 0.5]
    for i, value in enumerate(numeric):
        vec[_DIM - 8 + i] = value * 1.6  # numeric block weighs more
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


_WEIGHTS_PATH = Path(__file__).parent / "data" / "music_reco_weights.json"


def _load_pretrained() -> dict:
    try:
        return json.loads(_WEIGHTS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"head": [0.0] * _DIM, "bias": 0.0,
                "note": "pesi preaddestrati assenti: solo content-based"}


class MusicRecommender:
    """Content-based + pretrained head + online RL-style feedback."""

    def __init__(self, catalog: list[dict] | None = None):
        self.catalog = catalog if catalog is not None else seed_catalog()
        self._emb = {t["id"]: embed_track(t) for t in self.catalog}
        pretrained = _load_pretrained()
        self.head = list(pretrained.get("head") or [0.0] * _DIM)
        self.bias = float(pretrained.get("bias") or 0.0)
        self.pretrained_note = pretrained.get("note", "")
        self.feedback_counts: dict[str, int] = {}

    def taste_profile(self, liked_ids: list[str],
                      disliked_ids: list[str] | None = None) -> list[float]:
        profile = [0.0] * _DIM
        for tid in liked_ids or []:
            emb = self._emb.get(tid)
            if emb:
                for i, v in enumerate(emb):
                    profile[i] += v
        for tid in disliked_ids or []:
            emb = self._emb.get(tid)
            if emb:
                for i, v in enumerate(emb):
                    profile[i] -= 0.7 * v
        norm = math.sqrt(sum(v * v for v in profile)) or 1.0
        return [v / norm for v in profile]

    def recommend(self, liked_ids: list[str] | None = None,
                  disliked_ids: list[str] | None = None,
                  language: str | None = None, genre: str | None = None,
                  limit: int = 20, exclude_liked: bool = True) -> dict:
        liked = list(liked_ids or [])
        profile = self.taste_profile(liked, disliked_ids)
        scored = []
        for track in self.catalog:
            if exclude_liked and track["id"] in liked:
                continue
            if language and track["language"] != language:
                continue
            if genre and genre.lower() not in track["genre"].lower():
                continue
            emb = self._emb[track["id"]]
            content = _cosine(profile, emb) if liked else 0.0
            head = sum(h * e for h, e in zip(self.head, emb)) + self.bias
            # Cold start: pretrained head + energy/valence prior.
            prior = 0.35 * track["energy"] + 0.25 * track["valence"] \
                + 0.2 * track["danceability"]
            score = (0.62 * content + 0.23 * math.tanh(head)
                     + 0.15 * prior) if liked else \
                (0.55 * math.tanh(head) + 0.45 * prior)
            scored.append({**track, "score": round(score, 4),
                           "content_similarity": round(content, 4),
                           "pretrained_head": round(math.tanh(head), 4),
                           "why": self._why(track, liked)})
        scored.sort(key=lambda t: -t["score"])
        # Light diversity: at most 3 per artist in the returned page.
        page, per_artist = [], {}
        for track in scored:
            if per_artist.get(track["artist"], 0) >= 3:
                continue
            per_artist[track["artist"]] = \
                per_artist.get(track["artist"], 0) + 1
            page.append(track)
            if len(page) >= limit:
                break
        return {"recommendations": page, "catalog_size": len(self.catalog),
                "languages": sorted({t["language"]
                                     for t in self.catalog}),
                "cold_start": not liked,
                "model": "hashing-embedding content-based + pretrained "
                         "linear head + online feedback",
                "pretrained_note": self.pretrained_note}

    def _why(self, track: dict, liked_ids: list[str]) -> str:
        liked = [t for t in self.catalog if t["id"] in (liked_ids or [])]
        if not liked:
            return (f"Popolare nel catalogo {track['language'].upper()} · "
                    f"{track['genre']} · energia {track['energy']:.2f}")
        genres = {t["genre"] for t in liked}
        langs = {t["language"] for t in liked}
        reasons = []
        if track["genre"] in genres:
            reasons.append(f"stesso genere ({track['genre']})")
        if track["language"] in langs:
            reasons.append(f"lingua {track['language'].upper()}")
        avg_bpm = sum(t["bpm"] for t in liked) / len(liked)
        if abs(track["bpm"] - avg_bpm) <= 12:
            reasons.append(f"BPM vicino ({track['bpm']} vs {avg_bpm:.0f})")
        return " · ".join(reasons) or "Profilo sonoro simile ai preferiti"

    def feedback(self, track_id: str, event: str,
                 lr: float = 0.05) -> dict:
        """Online update of the head: play/complete +, skip/dislike -."""
        reward = {"play": 0.4, "complete": 1.0, "like": 1.0,
                  "skip": -0.6, "dislike": -1.0}.get(event, 0.0)
        emb = self._emb.get(track_id)
        if emb is None or reward == 0.0:
            return {"ok": False, "error": "brano/evento sconosciuto"}
        pred = math.tanh(sum(h * e for h, e in zip(self.head, emb))
                         + self.bias)
        error = reward - pred
        for i in range(_DIM):
            self.head[i] += lr * error * emb[i]
        self.bias += lr * error
        self.feedback_counts[event] = \
            self.feedback_counts.get(event, 0) + 1
        return {"ok": True, "track_id": track_id, "event": event,
                "reward": reward, "prediction_before": round(pred, 4),
                "feedback_counts": dict(self.feedback_counts)}


def explain_recommendation(track: dict, liked_titles: list[str] | None = None,
                           llm_config=None) -> dict:
    """Template explanation, optionally polished by local Qwen."""
    base = (f"Consigliato: {track.get('title')} — {track.get('artist')} "
            f"({track.get('genre')}, {str(track.get('language','')).upper()}, "
            f"{track.get('bpm')} BPM). Motivo: {track.get('why') or 'profilo simile'}.")
    if llm_config is not None:
        from .local_llm import chat
        out = chat([{"role": "user", "content":
                     "Spiega in 2 frasi perché consigliare questo brano "
                     f"a chi ama {liked_titles or []}: {track}"}],
                   config=llm_config)
        if out.get("source") != "rag-fallback":
            return {"explanation": out["answer"], "source": out["source"]}
    return {"explanation": base, "source": "template"}
