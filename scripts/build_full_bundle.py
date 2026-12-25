#!/usr/bin/env python3
"""Costruisce il bundle completo VTool (singolo zip sotto 2 GiB).

Solo libreria standard Python. Legge packaging/full-bundle-manifest.json,
seleziona i componenti per piattaforma rispettando il budget (required
sempre, optional greedy per priorita'), scarica con ripresa, genera gli
asset propri (LUT, texture 4K, template titoli, preset, docs offline),
scrive SOURCE_AND_LICENSES.md e produce
VTool-Full-<platform>-<version>.zip.

Se lo zip finale raggiunge o supera il budget il build FALLISCE (exit != 0)
e lo zip viene rimosso: niente bundle fuori budget spacciato per valido.

Uso:
    python scripts/build_full_bundle.py --dry-run --platform windows
    python scripts/build_full_bundle.py --platform linux --version 6.5.1.0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import struct
import sys
import tarfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile
import zlib
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_BUDGET_BYTES = 2147483648  # 2 GiB: limite asset GitHub Release
DEFAULT_VERSION = "6.5.1.0"
RECORD_ON_FIRST_BUILD = "record-on-first-build"
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_REQUIRED_FIELDS = (
    "id", "name", "platforms", "dest", "size_estimate_bytes",
    "license", "source", "sha256", "required", "priority", "notes",
)


# --------------------------------------------------------------------------
# Utilita' di base (importabili e testabili)
# --------------------------------------------------------------------------

def human_size(num_bytes: int) -> str:
    """Formatta una dimensione in byte come '1.85 GiB', '153.00 MiB', ..."""
    sign = "-" if num_bytes < 0 else ""
    value = float(abs(num_bytes))
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024.0 or unit == "TiB":
            if unit == "B":
                return f"{sign}{int(value)} B"
            return f"{sign}{value:.2f} {unit}"
        value /= 1024.0
    return f"{sign}{value:.2f} TiB"  # pragma: no cover


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """SHA-256 esadecimale di un file, letto a blocchi."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def tree_size_and_sha256(root: Path) -> tuple[int, str]:
    """Dimensione totale e hash ad albero di una cartella.

    L'hash ad albero e' lo SHA-256 della concatenazione, per ogni file in
    ordine di percorso relativo, di 'percorso\\0sha256-del-file\\n'. Serve
    per componenti senza un singolo file sorgente (core, asset generati).
    """
    digest = hashlib.sha256()
    total = 0
    files = sorted(
        (p for p in root.rglob("*") if p.is_file()),
        key=lambda p: p.relative_to(root).as_posix(),
    )
    for path in files:
        rel = path.relative_to(root).as_posix()
        total += path.stat().st_size
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(path).encode("ascii"))
        digest.update(b"\n")
    return total, digest.hexdigest()


def default_platform() -> str:
    return "windows" if sys.platform.startswith("win") else "linux"


def load_manifest(path: Path) -> dict:
    """Carica e valida il manifest JSON del bundle."""
    try:
        raw = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        raise FileNotFoundError(f"Manifest non trovato: {path}") from None
    try:
        manifest = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Manifest JSON non valido ({path}): {exc}") from None
    if not isinstance(manifest, dict):
        raise ValueError("Manifest non valido: la radice deve essere un oggetto JSON.")
    components = manifest.get("components")
    if not isinstance(components, list) or not components:
        raise ValueError("Manifest non valido: 'components' deve essere una lista non vuota.")
    seen_ids: set[str] = set()
    for comp in components:
        if not isinstance(comp, dict):
            raise ValueError("Manifest non valido: ogni componente deve essere un oggetto.")
        for field in _REQUIRED_FIELDS:
            if field not in comp:
                raise ValueError(
                    f"Manifest non valido: componente {comp.get('id', '?')!r} "
                    f"senza campo obbligatorio {field!r}."
                )
        if "url" not in comp and "urls" not in comp and "downloads" not in comp:
            raise ValueError(
                f"Manifest non valido: componente {comp['id']!r} senza "
                "'url', 'urls' o 'downloads' (usare url: null per i locali)."
            )
        if comp["id"] in seen_ids:
            raise ValueError(f"Manifest non valido: id duplicato {comp['id']!r}.")
        seen_ids.add(comp["id"])
        if not isinstance(comp["platforms"], list) or not comp["platforms"]:
            raise ValueError(f"Manifest non valido: 'platforms' vuoto per {comp['id']!r}.")
        size = comp["size_estimate_bytes"]
        if not isinstance(size, int) or size <= 0:
            raise ValueError(
                f"Manifest non valido: size_estimate_bytes deve essere un "
                f"intero positivo per {comp['id']!r}."
            )
    return manifest


def component_estimate(component: dict, platform: str) -> int:
    """Stima in byte del componente per la piattaforma data."""
    by_platform = component.get("size_estimate_bytes_by_platform") or {}
    if platform in by_platform:
        return int(by_platform[platform])
    return int(component["size_estimate_bytes"])


def select_components(
    components: list[dict], platform: str, budget_bytes: int
) -> tuple[list[dict], list[dict], int]:
    """Seleziona i componenti per piattaforma rispettando il budget.

    Regole: i required compatibili con la piattaforma sono sempre inclusi
    (ValueError se da soli superano il budget); gli optional sono aggiunti
    in ordine di priorita' decrescente finche' la stima totale ci sta nel
    budget (greedy), gli altri finiscono tra gli esclusi con il motivo.

    Ritorna (selected, excluded, total_estimate). Ogni elemento e' una copia
    del componente con '_estimate_bytes' aggiunto; gli esclusi hanno anche
    '_excluded_reason'. L'ordine dei selezionati segue il manifest.
    """
    if budget_bytes <= 0:
        raise ValueError(f"Budget non valido: {budget_bytes} byte.")
    compatible: list[dict] = []
    excluded: list[dict] = []
    for comp in components:
        entry = dict(comp)
        entry["_estimate_bytes"] = component_estimate(comp, platform)
        platforms = comp.get("platforms") or []
        if "all" in platforms or platform in platforms:
            compatible.append(entry)
        else:
            entry["_excluded_reason"] = f"piattaforma {platform} non compatibile"
            excluded.append(entry)

    required = [c for c in compatible if c.get("required")]
    optional = [c for c in compatible if not c.get("required")]
    required_total = sum(c["_estimate_bytes"] for c in required)
    if required_total > budget_bytes:
        raise ValueError(
            "Componenti obbligatori oltre budget: "
            f"{required_total} byte ({human_size(required_total)}) > "
            f"{budget_bytes} byte ({human_size(budget_bytes)}). "
            "Ridurre le stime/componenti o aumentare --budget-bytes."
        )

    total = required_total
    chosen_ids = {c["id"] for c in required}
    for comp in sorted(optional, key=lambda c: -int(c.get("priority", 0))):
        if total + comp["_estimate_bytes"] <= budget_bytes:
            total += comp["_estimate_bytes"]
            chosen_ids.add(comp["id"])
        else:
            comp["_excluded_reason"] = (
                "opzionale escluso: la stima non rientra nel budget residuo "
                f"({human_size(budget_bytes - total)} liberi, servono "
                f"{human_size(comp['_estimate_bytes'])})"
            )
            excluded.append(comp)

    selected = [c for c in compatible if c["id"] in chosen_ids]
    return selected, excluded, total


# --------------------------------------------------------------------------
# Download con ripresa e verifica hash
# --------------------------------------------------------------------------

def _is_pinned_sha256(value: object) -> bool:
    return isinstance(value, str) and bool(_SHA256_RE.match(value))


def download_with_resume(url: str, dest: Path) -> None:
    """Scarica url in dest riprendendo da un eventuale file .part."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.parent / (dest.name + ".part")
    existing = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": "VTool-Full-Bundle-Builder/1.0"}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"
        print(f"  Ripresa download da {human_size(existing)}: {url}")
    else:
        print(f"  Download: {url}")
    request = urllib.request.Request(url, headers=headers)
    try:
        response = urllib.request.urlopen(request, timeout=60)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and existing > 0:
            # Range non soddisfacibile: il .part e' gia' completo.
            print("  Il server segnala download gia' completo (HTTP 416).")
            part.replace(dest)
            return
        raise RuntimeError(f"Download fallito (HTTP {exc.code}): {url}") from None
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Download fallito ({exc.reason}): {url}") from None

    with response:
        status = getattr(response, "status", 200)
        append = existing > 0 and status == 206
        if existing > 0 and not append:
            print("  Il server non supporta la ripresa: ricomincio da zero.")
            existing = 0
        total_header = response.headers.get("Content-Length")
        expected = existing + int(total_header) if total_header else None
        downloaded = existing
        next_report = downloaded + 32 * 1024 * 1024
        with open(part, "ab" if append else "wb") as handle:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
                downloaded += len(chunk)
                if downloaded >= next_report:
                    suffix = f" / {human_size(expected)}" if expected else ""
                    print(f"    {human_size(downloaded)}{suffix}")
                    next_report = downloaded + 32 * 1024 * 1024
    if expected is not None and part.stat().st_size != expected:
        raise RuntimeError(
            f"Download incompleto per {url}: {part.stat().st_size} byte "
            f"su {expected} attesi. Il file .part resta per la ripresa."
        )
    part.replace(dest)
    print(f"  Scaricato: {dest.name} ({human_size(dest.stat().st_size)})")


def fetch_to_cache(url: str, cache_path: Path, pinned_sha256: object) -> str:
    """Garantisce il file in cache e ritorna lo sha256 misurato.

    Se lo sha256 e' pinnato (64 hex) viene verificato: un file in cache che
    non corrisponde viene riscaricato, e un download che non corrisponde fa
    fallire il build. Con 'record-on-first-build' si registra il misurato.
    """
    if cache_path.exists():
        measured = sha256_file(cache_path)
        if _is_pinned_sha256(pinned_sha256) and measured.lower() != str(pinned_sha256).lower():
            print(f"  Cache non valida per {cache_path.name} (sha256 diverso dal pinnato): riscarico.")
            cache_path.unlink()
        else:
            print(f"  In cache: {cache_path.name} ({human_size(cache_path.stat().st_size)})")
            return measured
    download_with_resume(url, cache_path)
    measured = sha256_file(cache_path)
    if _is_pinned_sha256(pinned_sha256) and measured.lower() != str(pinned_sha256).lower():
        cache_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Verifica sha256 fallita per {url}: misurato {measured}, "
            f"pinnato {pinned_sha256}. File rimosso dalla cache."
        )
    return measured


def get_downloads(component: dict, platform: str) -> list[dict]:
    """Elenco download del componente: [{url, dest_rel|None, sha256}].

    dest_rel e' il percorso file nel bundle per i download singoli (modelli,
    font); None per gli archivi da estrarre nella cartella dest.
    """
    downloads: list[dict] = []
    if component.get("downloads"):
        for entry in component["downloads"]:
            downloads.append({
                "url": entry["url"],
                "dest_rel": entry["dest"],
                "sha256": entry.get("sha256", component.get("sha256")),
            })
        return downloads
    url = None
    if component.get("urls"):
        url = component["urls"].get(platform)
        if not url:
            raise ValueError(
                f"Componente {component['id']!r}: nessun URL per la piattaforma {platform}."
            )
    elif component.get("url"):
        url = component["url"]
    if url:
        dest_rel = component["dest"] if component.get("dest_kind") == "file" else None
        downloads.append({"url": url, "dest_rel": dest_rel, "sha256": component.get("sha256")})
    return downloads


def _url_filename(url: str) -> str:
    name = Path(urllib.parse.unquote(urllib.parse.urlparse(url).path)).name
    if not name:
        raise ValueError(f"Impossibile ricavare il nome file dall'URL: {url}")
    return name


# --------------------------------------------------------------------------
# Estrazione archivi (zip / tar.xz) con protezione path traversal
# --------------------------------------------------------------------------

def _strip_common_prefix(names: list[str]) -> str:
    """Prefisso 'cartella/' comune a tutti i file, o '' se non c'e'."""
    parts_list = [n.split("/") for n in names if n and not n.endswith("/")]
    if not parts_list or any(len(p) < 2 for p in parts_list):
        return ""
    first = parts_list[0][0]
    if all(p[0] == first for p in parts_list):
        return first + "/"
    return ""


def _safe_target(dest: Path, rel_name: str) -> Path:
    target = (dest / rel_name).resolve()
    if not target.is_relative_to(dest.resolve()):
        raise RuntimeError(f"Archivio non sicuro: percorso fuori destinazione: {rel_name!r}")
    return target


def extract_archive(archive: Path, dest: Path) -> None:
    """Estrae zip/tar.* in dest, rimuovendo l'eventuale cartella radice unica."""
    dest.mkdir(parents=True, exist_ok=True)
    lower = archive.name.lower()
    if lower.endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            names = [n for n in zf.namelist() if not n.startswith("__MACOSX/")]
            prefix = _strip_common_prefix(names)
            for info in zf.infolist():
                name = info.filename
                if name.startswith("__MACOSX/") or name.endswith("/"):
                    continue
                rel = name[len(prefix):] if prefix and name.startswith(prefix) else name
                if not rel:
                    continue
                target = _safe_target(dest, rel)
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as src, open(target, "wb") as out:
                    shutil.copyfileobj(src, out, 1024 * 1024)
    elif lower.endswith((".tar.xz", ".tar.gz", ".tgz", ".tar.bz2", ".tar")):
        with tarfile.open(archive, "r:*") as tf:
            members = [m for m in tf.getmembers() if m.isfile()]
            prefix = _strip_common_prefix([m.name for m in members])
            for member in members:
                rel = member.name[len(prefix):] if prefix and member.name.startswith(prefix) else member.name
                if not rel:
                    continue
                target = _safe_target(dest, rel)
                target.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(member)
                if src is None:
                    continue
                with src, open(target, "wb") as out:
                    shutil.copyfileobj(src, out, 1024 * 1024)
                if member.mode & 0o111:
                    try:
                        os.chmod(target, 0o755)
                    except OSError:
                        pass
    else:
        raise RuntimeError(f"Formato archivio non supportato: {archive.name}")
    # Rende eseguibili i binari noti (zip Windows non conserva i permessi Unix).
    for path in dest.rglob("*"):
        if path.is_file() and (
            path.parent.name == "bin"
            or path.name in ("ffmpeg", "ffprobe", "ffplay", "realesrgan-ncnn-vulkan")
        ):
            try:
                os.chmod(path, 0o755)
            except OSError:
                pass


# --------------------------------------------------------------------------
# Asset generati: LUT .cube da formule
# --------------------------------------------------------------------------

def _clamp(value: float) -> float:
    return 0.0 if value < 0.0 else 1.0 if value > 1.0 else value


def _luma(r: float, g: float, b: float) -> float:
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _per_channel(fn):
    return lambda r, g, b: (_clamp(fn(r)), _clamp(fn(g)), _clamp(fn(b)))


def _saturation(factor: float):
    def transform(r, g, b):
        y = _luma(r, g, b)
        return tuple(_clamp(y + (c - y) * factor) for c in (r, g, b))
    return transform


def _channel_gain(gr: float, gg: float, gb: float):
    return lambda r, g, b: (_clamp(r * gr), _clamp(g * gg), _clamp(b * gb))


def _chain(*transforms):
    def transform(r, g, b):
        for fn in transforms:
            r, g, b = fn(r, g, b)
        return (r, g, b)
    return transform


def _bw(r, g, b):
    y = _luma(r, g, b)
    return (y, y, y)


def _sepia(r, g, b):
    return (
        _clamp(0.393 * r + 0.769 * g + 0.189 * b),
        _clamp(0.349 * r + 0.686 * g + 0.168 * b),
        _clamp(0.272 * r + 0.534 * g + 0.131 * b),
    )


def _duotone(shadow: tuple, highlight: tuple):
    def transform(r, g, b):
        y = _luma(r, g, b)
        return tuple(_clamp(s + (h - s) * y) for s, h in zip(shadow, highlight))
    return transform


def _teal_orange(r, g, b):
    y = _luma(r, g, b)
    return (
        _clamp(r * (0.92 + 0.22 * y)),
        _clamp(g * (1.00 + 0.04 * y)),
        _clamp(b * (1.14 - 0.30 * y)),
    )


# (slug, titolo, trasformazione RGB 0..1 -> RGB 0..1): LUT reali da formule.
LUT_TRANSFORMS: list[tuple[str, str, object]] = [
    ("identity", "Identita' (neutra)", lambda r, g, b: (r, g, b)),
    ("contrast-soft", "Contrasto morbido x1.15", _per_channel(lambda c: (c - 0.5) * 1.15 + 0.5)),
    ("contrast-strong", "Contrasto forte x1.40", _per_channel(lambda c: (c - 0.5) * 1.40 + 0.5)),
    ("contrast-low", "Contrasto basso x0.80", _per_channel(lambda c: (c - 0.5) * 0.80 + 0.5)),
    ("gamma-080", "Gamma 0.80 (schiarisce i mezzitoni)", _per_channel(lambda c: c ** 0.80)),
    ("gamma-125", "Gamma 1.25 (scurisce i mezzitoni)", _per_channel(lambda c: c ** 1.25)),
    ("saturation-050", "Saturazione 50%", _saturation(0.50)),
    ("saturation-150", "Saturazione 150%", _saturation(1.50)),
    ("saturation-200", "Saturazione 200%", _saturation(2.00)),
    ("bw", "Bianco e nero (luma Rec.709)", _bw),
    ("bw-contrast", "Bianco e nero contrastato", _chain(_bw, _per_channel(lambda c: (c - 0.5) * 1.35 + 0.5))),
    ("bw-faded", "Bianco e nero sbiadito", _chain(_bw, _per_channel(lambda c: c * 0.82 + 0.12))),
    ("sepia", "Seppia classica", _sepia),
    ("duotone-blue-orange", "Duotone blu/arancio", _duotone((0.05, 0.10, 0.25), (1.00, 0.75, 0.45))),
    ("duotone-teal-cream", "Duotone teal/crema", _duotone((0.02, 0.16, 0.18), (0.98, 0.94, 0.82))),
    ("duotone-noir-red", "Duotone noir/rosso", _duotone((0.03, 0.03, 0.05), (0.92, 0.28, 0.22))),
    ("teal-orange", "Teal & orange cinematografico", _teal_orange),
    ("warm", "Caldo (bilanciamento +rosso -blu)", _channel_gain(1.08, 1.00, 0.88)),
    ("cool", "Freddo (bilanciamento -rosso +blu)", _channel_gain(0.90, 1.00, 1.12)),
    ("faded-film", "Film sbiadito (neri sollevati, desaturato)",
     _chain(_saturation(0.75), _per_channel(lambda c: c * 0.82 + 0.12))),
    ("vivid", "Vivido (saturazione + contrasto)",
     _chain(_saturation(1.45), _per_channel(lambda c: (c - 0.5) * 1.18 + 0.5))),
    ("invert", "Negativo", _per_channel(lambda c: 1.0 - c)),
    ("posterize-6", "Posterizzazione 6 livelli", _per_channel(lambda c: round(c * 5) / 5)),
    ("lift-shadows", "Ombre sollevate", _per_channel(lambda c: c + (1.0 - c) * c * 0.35)),
    ("crush-blacks", "Neri schiacciati", _per_channel(lambda c: max(0.0, (c - 0.08) / 0.92))),
    ("highlight-rolloff", "Spalla morbida sulle alte luci", _per_channel(lambda c: 1.0 - (1.0 - c) ** 1.6)),
    ("red-boost", "Rosso accentuato", _channel_gain(1.15, 0.96, 0.96)),
    ("forest-green", "Verde foresta", _channel_gain(0.94, 1.12, 0.96)),
    ("blue-night", "Notte blu", _chain(_channel_gain(0.82, 0.92, 1.18), _per_channel(lambda c: c ** 1.10))),
    ("skin-soft", "Pelle morbida (caldo, desaturato, ombre aperte)",
     _chain(_channel_gain(1.05, 1.00, 0.94), _saturation(0.90),
            _per_channel(lambda c: c + (1.0 - c) * c * 0.18))),
]

LUT_SIZE = 33  # 33^3: risoluzione standard per LUT di color grading


def write_cube_lut(path: Path, title: str, transform, size: int = LUT_SIZE) -> None:
    """Scrive una LUT 3D .cube (ordine: R varia piu' veloce, come da spec)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(f'TITLE "{title}"\n')
        handle.write(f"LUT_3D_SIZE {size}\n")
        handle.write("DOMAIN_MIN 0.0 0.0 0.0\nDOMAIN_MAX 1.0 1.0 1.0\n")
        steps = [i / (size - 1) for i in range(size)]
        lines: list[str] = []
        for b in steps:
            for g in steps:
                for r in steps:
                    out_r, out_g, out_b = transform(r, g, b)
                    lines.append(f"{out_r:.6f} {out_g:.6f} {out_b:.6f}\n")
                if len(lines) >= 8192:
                    handle.writelines(lines)
                    lines.clear()
        handle.writelines(lines)


# --------------------------------------------------------------------------
# Asset generati: texture procedurali 4K PNG (streaming per righe)
# --------------------------------------------------------------------------

TEXTURE_WIDTH = 3840
TEXTURE_HEIGHT = 2160


def _png_chunk(handle, chunk_type: bytes, data: bytes) -> None:
    handle.write(struct.pack(">I", len(data)))
    handle.write(chunk_type)
    handle.write(data)
    handle.write(struct.pack(">I", zlib.crc32(chunk_type + data) & 0xFFFFFFFF))


def write_png_rgb(path: Path, width: int, height: int, rows) -> None:
    """PNG RGB 8-bit scritto in streaming: una riga alla volta in memoria."""
    path.parent.mkdir(parents=True, exist_ok=True)
    compressor = zlib.compressobj(level=1)
    with open(path, "wb") as handle:
        handle.write(b"\x89PNG\r\n\x1a\n")
        _png_chunk(handle, b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        for row in rows:
            if len(row) != width * 3:
                raise ValueError(f"Riga texture di lunghezza errata: {len(row)} != {width * 3}")
            compressed = compressor.compress(b"\x00" + row)
            if compressed:
                _png_chunk(handle, b"IDAT", compressed)
        tail = compressor.flush(zlib.Z_FINISH)
        if tail:
            _png_chunk(handle, b"IDAT", tail)
        _png_chunk(handle, b"IEND", b"")


def _rows_grain_fine(width: int, height: int, seed: int):
    rng = random.Random(seed)
    for _ in range(height):
        yield rng.randbytes(width * 3)


def _rows_grain_coarse(width: int, height: int, seed: int, block: int = 4):
    rng = random.Random(seed)
    blocks = math.ceil(width / block)
    row = b""
    for y in range(height):
        if y % block == 0:
            pixels = rng.randbytes(blocks * 3)
            row = b"".join(
                pixels[i * 3:(i + 1) * 3] * block for i in range(blocks)
            )[: width * 3]
        yield row


def _rows_vignette(width: int, height: int, seed: int = 0):
    step = 8
    segments = []
    for x in range(0, width, step):
        nx = ((x + step / 2) / width) * 2.0 - 1.0
        segments.append((nx * nx, min(step, width - x)))
    for y in range(height):
        ny = ((y + 0.5) / height) * 2.0 - 1.0
        ny2 = ny * ny
        parts = []
        for nx2, seg_width in segments:
            value = int(255 * max(0.0, 1.0 - 0.85 * (nx2 + ny2) / 2.0))
            parts.append(bytes((value, value, value)) * seg_width)
        yield b"".join(parts)


def _rows_gradient_vertical(width: int, height: int, seed: int = 0):
    for y in range(height):
        value = int(255 * y / max(1, height - 1))
        yield bytes((value, value, value)) * width


def _rows_paper_soft(width: int, height: int, seed: int, cell: int = 24):
    rng = random.Random(seed)
    cols = math.ceil(width / cell) + 1
    grid_rows = math.ceil(height / cell) + 1
    grid = [[rng.uniform(195.0, 240.0) for _ in range(cols)] for _ in range(grid_rows)]
    for y in range(height):
        gy = y / cell
        y0 = min(int(gy), grid_rows - 2)
        fy = gy - y0
        parts = []
        for cx in range(math.ceil(width / cell)):
            gx = cx + 0.5
            x0 = min(int(gx), cols - 2)
            fx = gx - x0
            top = grid[y0][x0] * (1 - fx) + grid[y0][x0 + 1] * fx
            bottom = grid[y0 + 1][x0] * (1 - fx) + grid[y0 + 1][x0 + 1] * fx
            value = int(top * (1 - fy) + bottom * fy)
            pixel = bytes((value, max(value - 6, 0), max(value - 20, 0)))
            parts.append(pixel * min(cell, width - cx * cell))
        yield b"".join(parts)


def _rows_scanlines(width: int, height: int, seed: int = 0):
    light = bytes((235, 235, 235)) * width
    dark = bytes((40, 40, 40)) * width
    for y in range(height):
        yield dark if y % 3 == 2 else light


# (file, titolo, generatore righe, seme)
TEXTURE_SPECS = [
    ("grain-fine-4k.png", "Grana fine RGB 4K (overlay film grain)", _rows_grain_fine, 20261225),
    ("grain-coarse-4k.png", "Grana grossa 4K (blocchi 4x4)", _rows_grain_coarse, 20261226),
    ("vignette-4k.png", "Vignetta radiale 4K", _rows_vignette, 0),
    ("gradient-vertical-4k.png", "Gradiente verticale nero-bianco 4K", _rows_gradient_vertical, 0),
    ("paper-soft-noise-4k.png", "Carta / noise morbido caldo 4K", _rows_paper_soft, 20261227),
    ("scanlines-4k.png", "Scanline CRT 4K (1 riga scura ogni 3)", _rows_scanlines, 0),
]


# --------------------------------------------------------------------------
# Asset generati: template titoli, preset, docs offline
# --------------------------------------------------------------------------

_TITLE_TEMPLATE_SPECS = [
    ("titolo-cinema", "Playfair Display", 700, 96, 2, "center", "#FFFFFF", "fade", 900),
    ("titolo-moderno", "Montserrat", 800, 84, 4, "left", "#FFFFFF", "slide-up", 650),
    ("titolo-minimal", "Inter", 500, 64, 1, "center", "#111111", "fade", 700),
    ("titolo-condensato", "Bebas Neue", 400, 120, 6, "center", "#FFFFFF", "kinetic", 500),
    ("titolo-documentario", "Oswald", 600, 72, 3, "left", "#F5F5F5", "slide-left", 600),
    ("titolo-codice", "JetBrains Mono", 600, 56, 0, "left", "#FFFFFF", "typewriter", 1400),
    ("sottotitolo-elegante", "Playfair Display", 500, 44, 1, "center", "#E8E8E8", "fade", 800),
    ("lower-third-news", "Inter", 700, 48, 1, "left", "#FFFFFF", "slide-left", 450),
    ("titolo-poster", "Montserrat", 900, 140, 8, "center", "#FFFFFF", "kinetic", 550),
    ("titolo-noir", "Oswald", 500, 88, 10, "center", "#FFFFFF", "fade", 1200),
    ("crediti-finali", "Inter", 400, 36, 1, "center", "#DDDDDD", "scroll-up", 8000),
    ("capitolo-numero", "Bebas Neue", 400, 180, 4, "center", "#FFFFFF", "fade", 1000),
]


def generate_title_templates(dest: Path) -> int:
    dest.mkdir(parents=True, exist_ok=True)
    index = []
    for slug, family, weight, size_px, tracking, align, color, animation, duration in _TITLE_TEMPLATE_SPECS:
        template = {
            "id": slug,
            "font_family": family,
            "font_weight": weight,
            "font_size_px": size_px,
            "letter_spacing_px": tracking,
            "alignment": align,
            "text_color": color,
            "background": "transparent",
            "shadow": {"offset_x": 0, "offset_y": 2, "blur_px": 8, "color": "rgba(0,0,0,0.45)"},
            "animation": animation,
            "duration_ms": duration,
            "safe_margin_percent": 5,
            "sample_text": "Titolo di esempio",
        }
        (dest / f"{slug}.json").write_text(
            json.dumps(template, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        index.append({"id": slug, "file": f"{slug}.json", "font_family": family})
    (dest / "index.json").write_text(
        json.dumps({"templates": index}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return len(index)


def generate_assets(dest: Path, repo_root: Path, target_mb: float | None = None) -> dict:
    """Asset pack ricco via scripts/generate_asset_pack.py dimensionato sul
    budget residuo (--target-mb), con fallback al generatore interno
    (LUT/texture/template) se lo script non esiste. Docs offline sempre
    copiati da docs/*.md se presenti."""
    dest.mkdir(parents=True, exist_ok=True)
    asset_script = repo_root / "scripts" / "generate_asset_pack.py"
    if asset_script.is_file() and target_mb and target_mb >= 20:
        import subprocess
        pack_dest = dest / "asset-pack"
        print(f"  Asset pack via generate_asset_pack.py --target-mb {target_mb:.0f} -> {pack_dest}")
        subprocess.run(
            [sys.executable, str(asset_script), "--out-dir", str(pack_dest),
             "--target-mb", f"{target_mb:.0f}"],
            check=True,
        )
        docs_src = repo_root / "docs"
        docs_count = 0
        if docs_src.is_dir():
            docs_dest = dest / "docs-offline"
            docs_dest.mkdir(parents=True, exist_ok=True)
            for doc in sorted(docs_src.glob("*.md")):
                shutil.copy2(doc, docs_dest / doc.name)
                docs_count += 1
        print(f"  Docs offline copiati da docs/*.md: {docs_count}")
        (dest / "README-GENERATED.md").write_text(
            "# Asset generati VTool\n\n"
            "`asset-pack/`: pack originale MIT generato da "
            "`scripts/generate_asset_pack.py` dimensionato sul budget residuo "
            "del bundle (LUT, preset, template, texture 4K, sample project; "
            "catalogo con sha256 in `asset-pack/asset-catalog.json`).\n"
            f"`docs-offline/`: {docs_count} documenti da `docs/` del repository.\n",
            encoding="utf-8")
        return {"asset_pack_target_mb": target_mb, "docs": docs_count}
    lut_dir = dest / "luts"
    for slug, title, transform in LUT_TRANSFORMS:
        write_cube_lut(lut_dir / f"{slug}.cube", f"VTool {title}", transform)
    print(f"  LUT .cube generate: {len(LUT_TRANSFORMS)} ({LUT_SIZE}^3)")

    texture_dir = dest / "textures"
    for filename, title, row_factory, seed in TEXTURE_SPECS:
        write_png_rgb(
            texture_dir / filename, TEXTURE_WIDTH, TEXTURE_HEIGHT,
            row_factory(TEXTURE_WIDTH, TEXTURE_HEIGHT, seed),
        )
        size = (texture_dir / filename).stat().st_size
        print(f"  Texture {filename} ({title}): {human_size(size)}")

    templates = generate_title_templates(dest / "title-templates")
    print(f"  Template titoli JSON generati: {templates}")

    presets_src = repo_root / "assets" / "presets"
    preset_count = 0
    if presets_src.is_dir():
        presets_dest = dest / "presets"
        presets_dest.mkdir(parents=True, exist_ok=True)
        for preset in sorted(presets_src.glob("*.json")):
            shutil.copy2(preset, presets_dest / preset.name)
            preset_count += 1
    print(f"  Preset copiati da assets/presets/: {preset_count}")

    docs_src = repo_root / "docs"
    docs_count = 0
    if docs_src.is_dir():
        docs_dest = dest / "docs-offline"
        docs_dest.mkdir(parents=True, exist_ok=True)
        for doc in sorted(docs_src.glob("*.md")):
            shutil.copy2(doc, docs_dest / doc.name)
            docs_count += 1
    print(f"  Docs offline copiati da docs/*.md: {docs_count}")

    readme = (
        "# Asset generati VTool\n\n"
        "Contenuti originali generati da `scripts/build_full_bundle.py` "
        "(licenza MIT, come VTool):\n\n"
        f"- `luts/`: {len(LUT_TRANSFORMS)} LUT 3D .cube {LUT_SIZE}^3 da formule "
        "(contrasto, gamma, saturazione, B/N, seppia, duotone, ecc.).\n"
        f"- `textures/`: {len(TEXTURE_SPECS)} texture procedurali PNG "
        f"{TEXTURE_WIDTH}x{TEXTURE_HEIGHT} (grana fine/grossa, vignetta, "
        "gradiente verticale, carta/noise morbido, scanline), generate in "
        "streaming per righe con la sola libreria standard.\n"
        f"- `title-templates/`: {templates} template titoli JSON (font OFL del bundle).\n"
        f"- `presets/`: {preset_count} preset JSON copiati da `assets/presets/` del repository.\n"
        f"- `docs-offline/`: {docs_count} documenti Markdown copiati da `docs/` del repository.\n"
    )
    (dest / "README-GENERATED.md").write_text(readme, encoding="utf-8")
    return {
        "luts": len(LUT_TRANSFORMS),
        "textures": len(TEXTURE_SPECS),
        "title_templates": templates,
        "presets": preset_count,
        "docs": docs_count,
    }


# --------------------------------------------------------------------------
# SOURCE_AND_LICENSES.md
# --------------------------------------------------------------------------

def _md_cell(text: object) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def write_source_and_licenses(
    path: Path,
    *,
    version: str,
    platform: str,
    records: list[dict],
    excluded: list[dict],
) -> None:
    lines = [
        f"# Sorgenti e licenze — VTool Full {version} ({platform})",
        "",
        f"Generato da `scripts/build_full_bundle.py` il "
        f"{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}. "
        "Gli SHA-256 sono quelli misurati sui file effettivamente inclusi "
        "in questo bundle; per core e asset generati (nessun singolo file "
        "sorgente) e' riportato l'hash ad albero: SHA-256 della lista "
        "ordinata `percorso relativo + sha256 del file`.",
        "",
        "| Componente | Fonte | Licenza | SHA-256 (misurato) | Dimensione reale |",
        "|---|---|---|---|---|",
    ]
    for record in records:
        lines.append(
            "| {name} | {source} | {license} | `{sha}` | {size} ({human}) |".format(
                name=_md_cell(record["name"]),
                source=_md_cell(record["source"]),
                license=_md_cell(record["license"]),
                sha=record["sha256"],
                size=record["size_bytes"],
                human=human_size(record["size_bytes"]),
            )
        )
    lines += [
        "",
        "## Note sulle licenze",
        "",
        "- **FFmpeg**: build LGPL-3.0 di BtbN (github.com/BtbN/FFmpeg-Builds). "
        "NON include libx264 ne' altri componenti GPL: per la codifica H.264 "
        "usare gli encoder nativi o hardware eventualmente presenti nella "
        "build. I file di licenza dell'archivio sono conservati in "
        "`tools/ffmpeg/`.",
        "- **Modelli**: Qwen2.5-1.5B-Instruct GGUF e' Apache-2.0; il modello "
        "Whisper ggml-small-q5_1 deriva dai modelli OpenAI Whisper (MIT) "
        "tramite whisper.cpp (MIT); U2-Net e' Apache-2.0 (xuebinqin/U-2-Net), "
        "distribuito tramite rembg (MIT). Il modello bria-rmbg NON e' "
        "incluso perche' rilasciato con licenza CC BY-NC (non commerciale).",
        "- **Real-ESRGAN** (se incluso): BSD-3-Clause, binari ncnn-vulkan "
        "ufficiali xinntao/Real-ESRGAN.",
        "- **Font**: SIL Open Font License 1.1 (OFL-1.1) da google/fonts; "
        "il file OFL.txt di ogni famiglia e' incluso accanto al font in "
        "`assets/fonts/<famiglia>/`.",
        "- **Asset generati** (`assets/generated/`): LUT, texture e template "
        "originali generati dalle formule in `scripts/build_full_bundle.py`, "
        "piu' preset e documentazione del repository VTool (MIT).",
        "- **VTool core**: MIT, build del repository VTool assemblata in CI "
        "(binari Rust, frontend Vue, componente nativo, docs).",
    ]
    if excluded:
        lines += ["", "## Componenti esclusi da questo bundle", ""]
        for comp in excluded:
            lines.append(
                f"- `{comp['id']}` ({_md_cell(comp['name'])}): "
                f"{_md_cell(comp.get('_excluded_reason', 'escluso'))}."
            )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------
# Build completo
# --------------------------------------------------------------------------

def print_selection(selected, excluded, total, budget, platform, version) -> None:
    print(f"Bundle VTool Full {version} — piattaforma {platform}")
    print(f"Budget: {budget} byte ({human_size(budget)})")
    print()
    print("Componenti selezionati (stime):")
    for comp in selected:
        kind = "required" if comp.get("required") else "optional"
        print(
            f"  {comp['id']:<28} {kind:<9} {human_size(comp['_estimate_bytes']):>10} "
            f"({comp['_estimate_bytes']:>12} byte)  {comp['name']} [{comp['license']}]"
        )
    if excluded:
        print()
        print("Componenti esclusi:")
        for comp in excluded:
            print(
                f"  {comp['id']:<28} {'required' if comp.get('required') else 'optional':<9} "
                f"{human_size(comp['_estimate_bytes']):>10}  "
                f"{comp.get('_excluded_reason', 'escluso')}"
            )
    margin = budget - total
    print()
    print(f"Totale stimato: {total} byte ({human_size(total)})")
    print(f"Margine sotto budget: {margin} byte ({human_size(margin)})")


def build_bundle(args: argparse.Namespace, manifest: dict, manifest_path: Path) -> Path:
    platform = args.platform
    budget = args.budget_bytes
    selected, excluded, total_estimate = select_components(
        manifest["components"], platform, budget
    )
    print_selection(selected, excluded, total_estimate, budget, platform, args.version)
    if args.dry_run:
        print()
        print("Dry-run: nessun download, nessun file generato.")
        return Path()

    repo_root = Path(args.repo_root).resolve()
    out_dir = Path(args.out_dir)
    cache_dir = Path(args.cache_dir)
    core_dir = Path(args.core_dir)
    staging = out_dir / f"bundle-{platform}-{args.version}"
    if staging.exists():
        resolved_out = out_dir.resolve()
        if not staging.resolve().is_relative_to(resolved_out):
            raise RuntimeError(f"Cartella di staging non sicura: {staging}")
        shutil.rmtree(staging)
    staging.mkdir(parents=True)

    records: list[dict] = []
    for comp in selected:
        print(f"\n[{comp['id']}] {comp['name']}")
        dest = staging / comp["dest"]
        if comp.get("generated"):
            # Budget residuo per l'asset pack: tutto lo spazio libero sotto
            # il limite 2GiB meno una riserva di sicurezza di 32MiB per
            # scostamenti stima/reale degli altri componenti. Se il residuo
            # e piccolo, il pack si riduce (mai sopra budget).
            residual = budget - (total_estimate - comp["_estimate_bytes"]) - 32 * 1024 * 1024
            target_mb = max(0.0, min(residual / (1024 * 1024), 700.0))
            print(f"  Budget residuo asset pack: target {target_mb:.0f}MiB "
                  f"(residuo {human_size(max(residual, 0))} dopo riserva 32MiB)")
            generate_assets(dest, repo_root, target_mb=target_mb)
            size, tree_sha = tree_size_and_sha256(dest)
            records.append({
                "name": comp["name"], "source": comp["source"],
                "license": comp["license"], "sha256": tree_sha, "size_bytes": size,
            })
            print(f"  Asset generati: {human_size(size)} reali (stima {human_size(comp['_estimate_bytes'])})")
            continue
        if comp.get("local_source") == "core-dir":
            if not core_dir.is_dir() or not any(core_dir.iterdir()):
                raise FileNotFoundError(
                    f"Core VTool non trovato in {core_dir} (componente required). "
                    "Assemblare prima dist-core (binari Rust + frontend/dist-app + docs) "
                    "oppure indicare --core-dir corretto."
                )
            shutil.copytree(core_dir, dest)
            size, tree_sha = tree_size_and_sha256(dest)
            records.append({
                "name": comp["name"], "source": comp["source"],
                "license": comp["license"], "sha256": tree_sha, "size_bytes": size,
            })
            print(f"  Core copiato da {core_dir}: {human_size(size)} reali")
            continue

        downloads = get_downloads(comp, platform)
        if not downloads:
            raise RuntimeError(
                f"Componente {comp['id']!r}: nessun download, non generato e "
                "senza sorgente locale: manifest incompleto."
            )
        for download in downloads:
            url = download["url"]
            filename = _url_filename(url)
            if download["dest_rel"]:
                cache_path = cache_dir / comp["id"] / download["dest_rel"]
            else:
                cache_path = cache_dir / comp["id"] / filename
            measured_sha = fetch_to_cache(url, cache_path, download.get("sha256"))
            if download["dest_rel"]:
                target = staging / download["dest_rel"]
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(cache_path, target)
                size = target.stat().st_size
                record_name = comp["name"]
                if len(downloads) > 1:
                    record_name = f"{comp['name']} — {Path(download['dest_rel']).parent.name}/{filename}"
                records.append({
                    "name": record_name, "source": url,
                    "license": comp["license"], "sha256": measured_sha,
                    "size_bytes": size,
                })
                print(f"  Incluso {download['dest_rel']}: {human_size(size)} sha256={measured_sha}")
            else:
                archive_size = cache_path.stat().st_size
                extract_archive(cache_path, dest)
                size, _ = tree_size_and_sha256(dest)
                records.append({
                    "name": comp["name"], "source": f"{comp['source']} — {url}",
                    "license": comp["license"], "sha256": measured_sha,
                    "size_bytes": size,
                })
                print(
                    f"  Archivio {filename} ({human_size(archive_size)}, "
                    f"sha256={measured_sha}) estratto in {comp['dest']}: "
                    f"{human_size(size)} reali"
                )

    shutil.copy2(manifest_path, staging / "full-bundle-manifest.json")
    write_source_and_licenses(
        staging / "SOURCE_AND_LICENSES.md",
        version=args.version, platform=platform,
        records=records, excluded=excluded,
    )
    staging_size, _ = tree_size_and_sha256(staging)
    print(f"\nStaging completo: {human_size(staging_size)} in {staging}")

    zip_name = f"VTool-Full-{platform}-{args.version}.zip"
    zip_path = out_dir / zip_name
    top_folder = f"VTool-Full-{platform}-{args.version}"
    files = sorted(
        (p for p in staging.rglob("*") if p.is_file()),
        key=lambda p: p.relative_to(staging).as_posix(),
    )
    print(f"Creazione zip {zip_path} ({len(files)} file, ZIP_DEFLATED livello 1)...")
    with zipfile.ZipFile(
        zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1
    ) as zf:
        for path in files:
            arcname = f"{top_folder}/{path.relative_to(staging).as_posix()}"
            zf.write(path, arcname)

    zip_size = zip_path.stat().st_size
    margin = budget - zip_size
    print(f"Dimensione esatta zip: {zip_size} byte ({human_size(zip_size)})")
    print(f"Margine sotto budget: {margin} byte ({human_size(margin)})")
    if zip_size >= budget:
        zip_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Bundle troppo grande: {zip_size} byte >= budget {budget} byte "
            f"(sforamento {human_size(zip_size - budget)}). Zip rimosso: "
            "ridurre i componenti opzionali o le dimensioni reali e riprovare."
        )
    print(f"OK: {zip_path} sotto budget di {human_size(margin)}.")
    return zip_path


def resolve_manifest_path(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit)
    candidates = [
        Path.cwd() / "packaging" / "full-bundle-manifest.json",
        Path(__file__).resolve().parent.parent / "packaging" / "full-bundle-manifest.json",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Costruisce il bundle completo VTool (zip singolo sotto 2 GiB)."
    )
    parser.add_argument("--platform", choices=("windows", "linux"), default=default_platform(),
                        help="Piattaforma del bundle (default: sistema corrente)")
    parser.add_argument("--version", default=DEFAULT_VERSION,
                        help=f"Versione VTool senza 'v' (default {DEFAULT_VERSION})")
    parser.add_argument("--budget-bytes", type=int, default=DEFAULT_BUDGET_BYTES,
                        help=f"Budget massimo zip in byte (default {DEFAULT_BUDGET_BYTES})")
    parser.add_argument("--dry-run", action="store_true",
                        help="Mostra selezione, stime, totale e margine senza scaricare nulla")
    parser.add_argument("--out-dir", default="dist-full",
                        help="Cartella di output (default dist-full)")
    parser.add_argument("--cache-dir", default=".bundle-cache",
                        help="Cache download con ripresa (default .bundle-cache)")
    parser.add_argument("--core-dir", default="dist-core",
                        help="Cartella core VTool assemblata (default dist-core)")
    parser.add_argument("--manifest", default=None,
                        help="Percorso manifest (default packaging/full-bundle-manifest.json)")
    parser.add_argument("--repo-root", default=str(Path(__file__).resolve().parent.parent),
                        help="Radice repository per preset/docs (default: padre di scripts/)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest_path = resolve_manifest_path(args.manifest)
    try:
        manifest = load_manifest(manifest_path)
        build_bundle(args, manifest, manifest_path)
    except (ValueError, FileNotFoundError, RuntimeError, OSError) as exc:
        print(f"ERRORE: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Interrotto dall'utente. I download parziali restano in cache per la ripresa.",
              file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
