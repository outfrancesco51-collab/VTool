"""Identify a song from a photo / screenshot / description.

Pipeline: image bytes -> Lens analysis (OCR text when tesseract is
available, colors/objects generic) -> parse "Artist - Title" patterns
from OCR/description -> fuzzy match against user library + seed
catalog metadata -> ranked candidates with explanation and next
actions (play if in library, search video, ask chatbot). This is
reverse-image/OCR assistance, not audio fingerprinting: if OCR finds
no text it says so and suggests a clearer cover/screenshot or typing
lyrics/title fragments. No facial recognition, no identity.
"""
from __future__ import annotations

import base64
import re
from difflib import SequenceMatcher

__all__ = ["identify_song", "parse_artist_title", "fuzzy_candidates"]


def parse_artist_title(text: str) -> list[dict]:
    """Extract candidate (artist,title) pairs from OCR/free text."""
    pairs = []
    for line in re.split(r"[\n\r]+", text or ""):
        line = line.strip(" \t|•·-–—")
        if len(line) < 3:
            continue
        m = re.match(r"(.{2,60}?)\s*[-–—:]\s*(.{2,80})", line)
        if m:
            pairs.append({"artist": m.group(1).strip(),
                          "title": m.group(2).strip(), "raw": line})
        elif len(line.split()) >= 2:
            pairs.append({"artist": "", "title": line, "raw": line})
    # Dedup preserving order.
    seen, out = set(), []
    for p in pairs:
        key = (p["artist"].lower(), p["title"].lower())
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out[:12]


def _similar(a: str, b: str) -> float:
    a, b = (a or "").lower(), (b or "").lower()
    if not a or not b:
        return 0.0
    ratio = SequenceMatcher(None, a, b).ratio()
    tokens_a, tokens_b = set(a.split()), set(b.split())
    jaccard = len(tokens_a & tokens_b) / max(1, len(tokens_a | tokens_b))
    containment = 1.0 if a in b or b in a else 0.0
    return max(ratio, jaccard, containment * 0.92)


def fuzzy_candidates(pairs: list[dict], catalog: list[dict],
                     limit: int = 8) -> list[dict]:
    scored = []
    for track in catalog or []:
        best = 0.0
        for pair in pairs or []:
            title_score = _similar(pair.get("title", ""),
                                   track.get("title", ""))
            artist_score = _similar(pair.get("artist", ""),
                                    track.get("artist", "")) \
                if pair.get("artist") else 0.0
            combined = (0.68 * title_score + 0.32 * artist_score
                        if pair.get("artist") else title_score)
            # Cross match: OCR line may be "Title Artist" swapped.
            swapped = _similar(pair.get("raw", ""),
                               f"{track.get('artist','')} "
                               f"{track.get('title','')}")
            best = max(best, combined, swapped * 0.95)
        if best >= 0.34:
            scored.append({**track, "match_score": round(best, 4),
                           "in_library": track.get("source")
                           == "user-library"})
    scored.sort(key=lambda t: (-t["match_score"],
                               not t["in_library"]))
    return scored[:limit]


def identify_song(image_b64: str = "", text: str = "",
                  description: str = "",
                  catalog: list[dict] | None = None) -> dict:
    """Photo/text -> ranked song candidates + human next steps."""
    ocr_text, lens_summary, lens_error = "", "", ""
    if image_b64:
        try:
            raw = base64.b64decode(str(image_b64).split(",", 1)[-1])
            if len(raw) > 12_000_000:
                raise ValueError("immagine troppo grande (max 12 MB)")
            from .lens import analyze_image
            result = analyze_image(raw, ocr=True)
            ocr_text = ((result.get("ocr") or {}).get("text") or "")
            objects = [str(o.get("label") or o) if isinstance(o, dict)
                       else str(o)
                       for o in (result.get("objects") or [])][:6]
            colors = [str(c.get("name") or c) if isinstance(c, dict)
                      else str(c) for c in (result.get("colors") or [])][:4]
            lens_summary = "; ".join(filter(None, [
                f"oggetti generici: {', '.join(objects)}" if objects else "",
                f"colori: {', '.join(colors)}" if colors else "",
                f"{result.get('width')}x{result.get('height')}"
                if result.get("width") else ""]))
            if not (result.get("ocr") or {}).get("available"):
                lens_error = ("OCR non disponibile su questo sistema "
                              "(tesseract assente): analisi visiva "
                              "generica eseguita, testo non estratto.")
        except Exception as exc:
            lens_error = f"Analisi immagine fallita: {exc}"
    combined_text = "\n".join(filter(None, [text, ocr_text, description]))
    pairs = parse_artist_title(combined_text)
    if catalog is None:
        from .music_reco import catalog_from_library, seed_catalog
        catalog = seed_catalog()
        try:
            from .music_player import LIBRARY
            catalog = catalog_from_library(
                [vars(t) for t in LIBRARY.tracks.values()]) + catalog
        except Exception:
            pass
    candidates = fuzzy_candidates(pairs, catalog)
    if candidates and candidates[0]["match_score"] >= 0.72:
        verdict = (f"Probabile brano: {candidates[0]['artist']} — "
                   f"{candidates[0]['title']} "
                   f"(match {candidates[0]['match_score']:.0%}).")
    elif candidates:
        verdict = ("Candidati possibili trovati: controlla autore/titolo, "
                   "il match non è certo.")
    elif image_b64 and not ocr_text and not text:
        verdict = ("Non riesco a leggere testo dalla foto: prova una "
                   "cover/screenshot più nitido, oppure scrivi un "
                   "frammento di titolo/testo e riprovo subito.")
    else:
        verdict = ("Nessun match convincente in libreria/catalogo: "
                   "aggiungi artista, album, anno o una frase del testo.")
    return {"ok": True, "verdict": verdict, "ocr_text": ocr_text,
            "lens_summary": lens_summary, "lens_note": lens_error,
            "parsed": pairs, "candidates": candidates,
            "actions": ["play_if_in_library", "search_video",
                        "add_to_queue", "ask_chatbot"],
            "method": "OCR + vision generica + fuzzy match metadati "
                      "(non fingerprint audio, no identità)"}
