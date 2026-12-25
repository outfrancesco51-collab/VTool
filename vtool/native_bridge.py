"""Bridge verso il core nativo C++20 (``native/``), con fallback Python.

Hash percettivi (dHash/aHash) per dedup quasi-duplicati di immagini e
thumbnail, distanza di Hamming, coseno e ranking top-k veloce per gli
embedding testuali/visivi. Se il binario ``vtool_native`` e' presente
(env ``VTOOL_NATIVE_BIN``, ``native/build/``, ``native/`` o PATH) le
chiamate vanno a lui via JSON su stdin/stdout; altrimenti gira il
fallback Python puro, che implementa *gli stessi* algoritmi (resize
area-average, tie-break per indice crescente) e da' risultati identici.

Uso tipico::

    from vtool.native_bridge import dhash, nearest_hashes, topk_cosine
    h = dhash(gray_rows)                 # righe annidate o flat+w/h
    dup = nearest_hashes(h, known, k=5)  # [(indice, distanza), ...]
    best = topk_cosine(query_vec, doc_vecs, k=10)

``build_native()`` compila il binario (CMake se c'e', altrimenti
g++/c++/clang++ diretto) e ritorna il Path, o None se manca un
compilatore: mai un'eccezione per l'assenza del toolchain.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from pathlib import Path

_NATIVE_DIR = Path(__file__).resolve().parents[1] / "native"
_EXE = "vtool_native.exe" if os.name == "nt" else "vtool_native"


# ----------------------------------------------------------------------
# Localizzazione / build del binario
# ----------------------------------------------------------------------
def find_binary() -> Path | None:
    """Binario nativo se disponibile, altrimenti None (fallback Python)."""
    env = os.environ.get("VTOOL_NATIVE_BIN")
    candidates = [Path(env)] if env else []
    candidates += [_NATIVE_DIR / "build" / _EXE, _NATIVE_DIR / _EXE]
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    found = shutil.which("vtool_native")
    return Path(found) if found else None


def build_native(build_dir=None) -> Path | None:
    """Compila ``native/`` in ``build_dir`` (default ``native/build``).

    Ritorna il Path del binario, o None se non c'e' un compilatore o la
    build fallisce: chi chiama ricade sul fallback Python.
    """
    build_dir = Path(build_dir) if build_dir else _NATIVE_DIR / "build"
    binary = build_dir / _EXE
    try:
        build_dir.mkdir(parents=True, exist_ok=True)
        if shutil.which("cmake"):
            subprocess.run(
                ["cmake", "-S", str(_NATIVE_DIR), "-B", str(build_dir),
                 "-DCMAKE_BUILD_TYPE=Release"],
                check=True, capture_output=True, timeout=300)
            subprocess.run(["cmake", "--build", str(build_dir),
                            "--config", "Release"],
                           check=True, capture_output=True, timeout=300)
            # Generatori multi-config (VS) mettono l'exe in Release/.
            alt = build_dir / "Release" / _EXE
            if not binary.exists() and alt.exists():
                return alt
        else:
            compiler = next((c for c in ("g++", "c++", "clang++")
                             if shutil.which(c)), None)
            if not compiler:
                return None
            subprocess.run(
                [compiler, "-std=c++20", "-O2",
                 f"-I{_NATIVE_DIR / 'include'}",
                 str(_NATIVE_DIR / "src" / "main.cpp"), "-o", str(binary)],
                check=True, capture_output=True, timeout=300)
    except (OSError, subprocess.SubprocessError):
        return None
    return binary if binary.is_file() else None


def _run_native(request: dict, binary: Path | None = None) -> dict | None:
    """Una richiesta JSON al binario; None se assente o irraggiungibile."""
    binary = binary or find_binary()
    if binary is None:
        return None
    try:
        proc = subprocess.run([str(binary)], input=json.dumps(request),
                              capture_output=True, text=True, timeout=30)
        reply = json.loads(proc.stdout.strip().splitlines()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None
    if "error" in reply:
        raise ValueError(reply["error"])
    return reply


# ----------------------------------------------------------------------
# Fallback Python puro (identico al C++)
# ----------------------------------------------------------------------
def _flatten(pixels, width, height):
    """Accetta righe annidate o flat+width/height; ritorna (flat, w, h)."""
    rows = list(pixels)
    if rows and isinstance(rows[0], (list, tuple)):
        height = len(rows)
        width = len(rows[0])
        if any(len(r) != width for r in rows):
            raise ValueError("ragged pixel rows")
        return [float(v) for r in rows for v in r], width, height
    if width is None or height is None:
        raise ValueError("width/height required for flat pixels")
    flat = [float(v) for v in rows]
    if len(flat) != width * height:
        raise ValueError("pixels size != width*height")
    return flat, width, height


def _resize_gray(flat, width, height, out_w, out_h):
    """Area-average resize: stessa definizione del core C++."""
    out = []
    for oy in range(out_h):
        y0, y1 = oy * height / out_h, (oy + 1) * height / out_h
        for ox in range(out_w):
            x0, x1 = ox * width / out_w, (ox + 1) * width / out_w
            total = 0.0
            for y in range(int(y0), math.ceil(y1)):
                wy = min(y1, y + 1.0) - max(y0, float(y))
                if wy <= 0:
                    continue
                for x in range(int(x0), math.ceil(x1)):
                    wx = min(x1, x + 1.0) - max(x0, float(x))
                    if wx > 0:
                        total += flat[y * width + x] * wx * wy
            out.append(total / ((x1 - x0) * (y1 - y0)))
    return out


def _check_hash_size(hash_size):
    if not 1 <= hash_size <= 8:
        raise ValueError("hash_size must be in [1, 8]")


def _dhash_py(flat, width, height, hash_size):
    small = _resize_gray(flat, width, height, hash_size + 1, hash_size)
    result = 0
    for y in range(hash_size):
        for x in range(hash_size):
            result = (result << 1) | int(
                small[y * (hash_size + 1) + x]
                > small[y * (hash_size + 1) + x + 1])
    return result


def _ahash_py(flat, width, height, hash_size):
    small = _resize_gray(flat, width, height, hash_size, hash_size)
    mean = sum(small) / len(small)
    result = 0
    for v in small:
        result = (result << 1) | int(v > mean)
    return result


def _cosine_py(a, b):
    if len(a) != len(b):
        raise ValueError("cosine: dimension mismatch")
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a)
    nb = sum(y * y for y in b)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (math.sqrt(na) * math.sqrt(nb))


def _as_hash(value) -> int:
    return int(value, 0) if isinstance(value, str) else int(value)


# ----------------------------------------------------------------------
# API pubblica (nativo se c'e', altrimenti fallback identico)
# ----------------------------------------------------------------------
def dhash(pixels, width=None, height=None, hash_size=8,
          prefer_native=True) -> int:
    """dHash percettivo: bit = pixel piu' chiaro del vicino destro."""
    _check_hash_size(hash_size)
    flat, width, height = _flatten(pixels, width, height)
    if prefer_native:
        reply = _run_native({"op": "dhash", "width": width, "height": height,
                             "pixels": flat, "hash_size": hash_size})
        if reply is not None:
            return int(reply["hash"], 16)
    return _dhash_py(flat, width, height, hash_size)


def ahash(pixels, width=None, height=None, hash_size=8,
          prefer_native=True) -> int:
    """aHash percettivo: bit = pixel sopra la media."""
    _check_hash_size(hash_size)
    flat, width, height = _flatten(pixels, width, height)
    if prefer_native:
        reply = _run_native({"op": "ahash", "width": width, "height": height,
                             "pixels": flat, "hash_size": hash_size})
        if reply is not None:
            return int(reply["hash"], 16)
    return _ahash_py(flat, width, height, hash_size)


def hamming(a, b, prefer_native=True) -> int:
    """Distanza di Hamming tra due hash (int o stringa hex)."""
    a, b = _as_hash(a), _as_hash(b)
    if prefer_native:
        reply = _run_native({"op": "hamming", "a": hex(a), "b": hex(b)})
        if reply is not None:
            return int(reply["distance"])
    return bin(a ^ b).count("1")


def cosine(a, b, prefer_native=True) -> float:
    """Similarita' coseno; 0.0 se un vettore e' nullo."""
    a = [float(v) for v in a]
    b = [float(v) for v in b]
    if len(a) != len(b):
        raise ValueError("cosine: dimension mismatch")
    if prefer_native:
        reply = _run_native({"op": "cosine", "a": a, "b": b})
        if reply is not None:
            return float(reply["score"])
    return _cosine_py(a, b)


def topk_cosine(query, vectors, k=10, prefer_native=True):
    """Top-k vettori per coseno con query: [(indice, score), ...].

    Ordine decrescente, pari merito all'indice piu' basso; k e' clampato
    al numero di vettori.
    """
    if k < 0:
        raise ValueError("k must be >= 0")
    query = [float(v) for v in query]
    vectors = [[float(v) for v in vec] for vec in vectors]
    if any(len(vec) != len(query) for vec in vectors):
        raise ValueError("topk: dimension mismatch")
    if prefer_native and vectors:
        reply = _run_native({"op": "topk", "query": query,
                             "vectors": vectors, "k": k})
        if reply is not None:
            return list(zip(reply["indices"], reply["scores"]))
    scored = sorted(((_cosine_py(query, vec), i)
                     for i, vec in enumerate(vectors)),
                    key=lambda t: (-t[0], t[1]))
    return [(i, s) for s, i in scored[:k]]


def nearest_hashes(target, hashes, k=10, prefer_native=True):
    """k hash piu' vicini a target: [(indice, distanza), ...] crescente."""
    if k < 0:
        raise ValueError("k must be >= 0")
    target = _as_hash(target)
    hashes = [_as_hash(h) for h in hashes]
    if prefer_native and hashes:
        reply = _run_native({"op": "nearest_hashes", "hash": hex(target),
                             "hashes": [hex(h) for h in hashes], "k": k})
        if reply is not None:
            return list(zip(reply["indices"], reply["distances"]))
    ranked = sorted(((bin(target ^ h).count("1"), i)
                     for i, h in enumerate(hashes)),
                    key=lambda t: (t[0], t[1]))
    return [(i, d) for d, i in ranked[:k]]


# ----------------------------------------------------------------------
# Ponte FFI C ABI (libreria condivisa vtool_ffi da native/, via ctypes)
#
# Contratto: native/include/vtool_ffi.h
#   const char* vtool_ffi_version(void)
#   int vtool_ffi_composite_demo(uint8_t* rgba, int w, int h, float t)
#   int vtool_ffi_fx_apply(uint8_t* rgba, int w, int h,
#                          const char* effect, float amount)
#   int vtool_ffi_psd_info(const uint8_t* data, size_t len,
#                          char* json_out, size_t json_cap)
#
# Strategia di migrazione graduale: il core compositing/FX vive in
# Rust (vtool-composite) e C++ (native/vtool_fx.hpp); Python resta la
# shell per ricerca/download/AI/chat e chiama il core nativo da qui
# quando la libreria e' presente. Se la libreria manca, ogni funzione
# ritorna None/False in modo pulito: mai eccezioni per assenza del
# binario, il chiamante usa il percorso Python/Rust esistente.
# ----------------------------------------------------------------------
import ctypes

_FFI_NAMES = {
    "nt": ("vtool_ffi.dll",),
    "posix": ("libvtool_ffi.so", "libvtool_ffi.dylib"),
}[os.name if os.name in ("nt", "posix") else "posix"]

_ffi_lib = None
_ffi_tried = False


def find_ffi_library() -> Path | None:
    """Libreria condivisa vtool_ffi se trovata, altrimenti None.

    Cerca in: env VTOOL_FFI_LIB, native/build/, native/build/Release/,
    native/, PATH di sistema (ctypes.util.find_library).
    """
    env = os.environ.get("VTOOL_FFI_LIB")
    candidates = [Path(env)] if env else []
    for name in _FFI_NAMES:
        candidates += [_NATIVE_DIR / "build" / name,
                       _NATIVE_DIR / "build" / "Release" / name,
                       _NATIVE_DIR / name]
    for cand in candidates:
        if cand.is_file():
            return cand
    import ctypes.util
    found = ctypes.util.find_library("vtool_ffi")
    return Path(found) if found else None


def load_ffi():
    """Carica (una volta) la libreria FFI con firme ctypes dichiarate.

    Ritorna l'oggetto CDLL oppure None se la libreria manca o non si
    carica: fallback pulito, nessuna eccezione.
    """
    global _ffi_lib, _ffi_tried
    if _ffi_tried:
        return _ffi_lib
    _ffi_tried = True
    path = find_ffi_library()
    if path is None:
        return None
    try:
        lib = ctypes.CDLL(str(path))
        lib.vtool_ffi_version.restype = ctypes.c_char_p
        lib.vtool_ffi_version.argtypes = []
        lib.vtool_ffi_composite_demo.restype = ctypes.c_int
        lib.vtool_ffi_composite_demo.argtypes = [
            ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_float]
        lib.vtool_ffi_fx_apply.restype = ctypes.c_int
        lib.vtool_ffi_fx_apply.argtypes = [
            ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_char_p, ctypes.c_float]
        lib.vtool_ffi_psd_info.restype = ctypes.c_int
        lib.vtool_ffi_psd_info.argtypes = [
            ctypes.c_char_p, ctypes.c_size_t,
            ctypes.c_char_p, ctypes.c_size_t]
    except (OSError, AttributeError):
        _ffi_lib = None
        return None
    _ffi_lib = lib
    return lib


def ffi_available() -> bool:
    """True se la libreria nativa FFI e' presente e caricabile."""
    return load_ffi() is not None


def ffi_version() -> str | None:
    """Versione dichiarata dalla libreria nativa, o None se assente."""
    lib = load_ffi()
    if lib is None:
        return None
    raw = lib.vtool_ffi_version()
    return raw.decode("utf-8", "replace") if raw else None


def ffi_composite_demo(width: int, height: int,
                       time_s: float = 1.2) -> bytes | None:
    """Frame demo compositing RGBA8 (width*height*4 byte) dal core C++.

    None se la libreria manca o il render nativo fallisce.
    """
    if width <= 0 or height <= 0:
        raise ValueError("width/height must be > 0")
    lib = load_ffi()
    if lib is None:
        return None
    buf = ctypes.create_string_buffer(width * height * 4)
    rc = lib.vtool_ffi_composite_demo(buf, width, height,
                                      ctypes.c_float(time_s))
    return buf.raw if rc == 0 else None


def ffi_fx_apply(rgba: bytearray, width: int, height: int,
                 effect: str, amount: float = 1.0) -> bool:
    """Applica un effetto FX nativo in-place su buffer RGBA8.

    Effetti: invert, grayscale, vignette, grain, posterize, chromatic,
    blur, glow. False se libreria assente o effetto sconosciuto.
    """
    if len(rgba) != width * height * 4:
        raise ValueError("rgba size != width*height*4")
    lib = load_ffi()
    if lib is None:
        return False
    buf = (ctypes.c_char * len(rgba)).from_buffer(rgba)
    rc = lib.vtool_ffi_fx_apply(buf, width, height,
                                effect.encode("utf-8"),
                                ctypes.c_float(amount))
    return rc == 0


def ffi_psd_info(data: bytes) -> dict | None:
    """Info header PSD (dimensioni/canali/depth/color mode) via nativo.

    None se libreria assente o dati non PSD. Il parsing completo dei
    layer vive in Rust: vtool-cli psd-info / psd-layers.
    """
    lib = load_ffi()
    if lib is None:
        return None
    needed = lib.vtool_ffi_psd_info(bytes(data), len(data), None, 0)
    if needed <= 0:
        return None
    buf = ctypes.create_string_buffer(needed + 1)
    rc = lib.vtool_ffi_psd_info(bytes(data), len(data), buf, needed + 1)
    if rc <= 0:
        return None
    try:
        return json.loads(buf.value.decode("utf-8"))
    except ValueError:
        return None
