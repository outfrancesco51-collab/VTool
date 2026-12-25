#!/usr/bin/env python3
"""Genera l'asset pack di compositing di VTool (solo libreria standard).

Tutti gli asset sono originali e procedurali: LUT .cube calcolate da formule,
preset effetti/titoli JSON, template di progetto .vtoolproj, texture/overlay
PNG generati riga per riga (memoria limitata) e un progetto di esempio.
Licenza degli asset generati: MIT (vedi LICENSE-ASSETS.txt nel pack).

Deterministico: stesso seed + stesso target + stessa risoluzione texture
=> stessi file e stessi sha256. Nessun timestamp viene scritto nei file.
In questo script 1 MB = 1 MiB (1024*1024 byte). Il totale reale del pack,
catalogo incluso, non supera mai --target-mb: ogni asset viene misurato
dopo la scrittura e scartato se sforerebbe il budget residuo.

Uso:
    python3 scripts/generate_asset_pack.py --dry-run --target-mb 400
    python3 scripts/generate_asset_pack.py --out-dir dist-assets --target-mb 300
"""

from __future__ import annotations

import argparse
import binascii
import hashlib
import json
import math
import os
import random
import statistics
import struct
import sys
import zlib
from pathlib import Path

MIB = 1024 * 1024
CATALOG_NAME = "asset-catalog.json"
LICENSE_NAME = "LICENSE-ASSETS.txt"
LICENSE_LINE = "MIT - asset originali generati da script VTool"

LICENSE_TEXT = """\
Asset pack VTool - licenza MIT

Copyright (c) VTool contributors

Tutti gli asset in questo pack (LUT, preset, template, texture, overlay e
progetto di esempio) sono opere originali generate proceduralmente dallo
script scripts/generate_asset_pack.py di VTool. Non contengono fotografie
stock, font, campioni audio o materiale di terzi: i nomi di font nei preset
titoli sono solo suggerimenti di famiglie con licenza OFL, i font non sono
inclusi nel pack.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
"""

CATEGORY_ORDER = [
    "lut",
    "preset-effetti",
    "preset-titoli",
    "template-progetto",
    "texture",
    "sample-project",
    "licenza",
    "catalogo",
]


# --------------------------------------------------------------------------
# Modello asset
# --------------------------------------------------------------------------

class AssetSpec:
    """Un asset pianificato: percorso, categoria, stima e come generarlo."""

    __slots__ = ("path", "category", "tags", "kind", "name", "est_bytes",
                 "seed", "params", "content")

    def __init__(self, path, category, tags, kind, name, est_bytes,
                 seed=0, params=None, content=None):
        self.path = path            # percorso relativo POSIX dentro il pack
        self.category = category
        self.tags = tags
        self.kind = kind            # lut/preset/title/template/texture/...
        self.name = name
        self.est_bytes = est_bytes
        self.seed = seed
        self.params = params or {}
        self.content = content      # asset testuali gia' serializzati


def parse_texture_size(text):
    """'3840x2160' -> (3840, 2160). Accetta anche una tupla (W, H)."""
    if isinstance(text, (tuple, list)):
        w, h = int(text[0]), int(text[1])
    else:
        parts = str(text).lower().split("x")
        if len(parts) != 2:
            raise ValueError(f"texture-size non valida: {text!r} (atteso WxH)")
        w, h = int(parts[0]), int(parts[1])
    if w < 16 or h < 16:
        raise ValueError(f"texture-size troppo piccola: {w}x{h}")
    return w, h


def _catalog_reserve(n_assets: int, n_excluded: int = 0) -> int:
    """Stima prudente della dimensione di asset-catalog.json."""
    return 3072 + 640 * (n_assets + 1) + 48 * min(n_excluded, 128)


def _clamp01(v: float) -> float:
    return 0.0 if v < 0.0 else 1.0 if v > 1.0 else v


def _clamp255(v: float) -> int:
    return 0 if v < 0 else 255 if v > 255 else int(round(v))


def _json_bytes(obj) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


# --------------------------------------------------------------------------
# LUT .cube da formule
# --------------------------------------------------------------------------

def _pow01(v, exponent):
    """Potenza su valore clampato: niente complessi da basi negative."""
    return _clamp01(v) ** exponent


def _luma(r, g, b):
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _saturate(r, g, b, amount):
    y = _luma(r, g, b)
    return (y + (r - y) * amount, y + (g - y) * amount, y + (b - y) * amount)


def _s_curve(v, amount):
    """Curva a S morbida: amount>0 aumenta il contrasto, <0 lo riduce."""
    smooth = v * v * (3.0 - 2.0 * v)
    return v + (smooth - v) * amount


def _contrast_rgb(r, g, b, amount):
    return (_s_curve(r, amount), _s_curve(g, amount), _s_curve(b, amount))


def _lift_gain(v, lift, gain):
    return lift + v * gain


def _split_tone(r, g, b, shadow, highlight, amount):
    y = _luma(r, g, b)
    sh = (1.0 - y) ** 2 * amount
    hi = y ** 2 * amount
    return (
        r + shadow[0] * sh + highlight[0] * hi,
        g + shadow[1] * sh + highlight[1] * hi,
        b + shadow[2] * sh + highlight[2] * hi,
    )


def _posterize_soft(v, levels, amount):
    q = round(v * (levels - 1)) / (levels - 1)
    return v + (q - v) * amount


def _mix_matrix(r, g, b, m):
    return (
        m[0][0] * r + m[0][1] * g + m[0][2] * b,
        m[1][0] * r + m[1][1] * g + m[1][2] * b,
        m[2][0] * r + m[2][1] * g + m[2][2] * b,
    )


def _lut_transform(name, r, g, b, params=None):
    """Trasformazione matematica vera e diversa per ogni LUT."""
    if name == "cinema-teal-soft":
        r, g, b = _contrast_rgb(r, g, b, 0.28)
        r, g, b = _saturate(r, g, b, 0.92)
        r, g, b = _split_tone(r, g, b, (-0.03, 0.05, 0.07), (0.07, 0.03, -0.04), 0.55)
        r, g, b = (_lift_gain(r, 0.02, 0.96), _lift_gain(g, 0.02, 0.96),
                   _lift_gain(b, 0.02, 0.96))
    elif name == "cinema-contrast":
        r, g, b = _contrast_rgb(r, g, b, 0.48)
        r, g, b = _saturate(r, g, b, 1.08)
        r, g, b = _split_tone(r, g, b, (-0.02, 0.01, 0.04), (0.05, 0.02, -0.03), 0.4)
    elif name == "anime-cel":
        r, g, b = _saturate(r, g, b, 1.35)
        r, g, b = (_posterize_soft(r, 7, 0.55), _posterize_soft(g, 7, 0.55),
                   _posterize_soft(b, 7, 0.55))
        r, g, b = _contrast_rgb(r, g, b, 0.22)
        r, g, b = (_pow01(r, 0.94), _pow01(g, 0.94), _pow01(b, 0.94))
    elif name == "bn-puro":
        y = _luma(r, g, b)
        r = g = b = y
    elif name == "bn-soft":
        y = _s_curve(_luma(r, g, b), 0.35)
        r = g = b = _lift_gain(y, 0.045, 0.92)
    elif name == "vhs":
        r, g, b = _mix_matrix(r, g, b,
                              ((0.86, 0.14, 0.0), (0.08, 0.84, 0.08), (0.0, 0.16, 0.84)))
        r, g, b = _saturate(r, g, b, 0.74)
        r, g, b = _contrast_rgb(r, g, b, 0.16)
        r, g, b = _split_tone(r, g, b, (0.05, -0.02, 0.06), (-0.02, 0.05, -0.02), 0.5)
        r, g, b = (_lift_gain(r, 0.06, 0.88), _lift_gain(g, 0.06, 0.88),
                   _lift_gain(b, 0.06, 0.88))
    elif name == "film-35mm":
        r, g, b = _mix_matrix(r, g, b,
                              ((1.05, 0.02, -0.02), (0.01, 1.0, 0.0), (-0.03, 0.02, 0.96)))
        r, g, b = _contrast_rgb(r, g, b, 0.32)
        r, g, b = _saturate(r, g, b, 0.95)
        r, g, b = (_lift_gain(r, 0.03, 0.94), _lift_gain(g, 0.03, 0.94),
                   _lift_gain(b, 0.03, 0.94))
    elif name == "noir":
        y = _luma(r, g, b) ** 1.28
        y = _s_curve(y, 0.62)
        r = g = b = y
    elif name == "sepia-warm":
        y = _s_curve(_luma(r, g, b), 0.18)
        r, g, b = (y * 1.08 + 0.07, y * 0.92 + 0.035, y * 0.68)
    elif name == "duotone-grigio":
        y = _s_curve(_luma(r, g, b), 0.25)
        dark, light = (0.05, 0.07, 0.11), (0.96, 0.94, 0.90)
        r = dark[0] + (light[0] - dark[0]) * y
        g = dark[1] + (light[1] - dark[1]) * y
        b = dark[2] + (light[2] - dark[2]) * y
    elif name == "faded":
        r, g, b = _saturate(r, g, b, 0.62)
        r, g, b = (_lift_gain(r, 0.13, 0.74), _lift_gain(g, 0.12, 0.75),
                   _lift_gain(b, 0.11, 0.76))
        r, g, b = _contrast_rgb(r, g, b, -0.18)
    elif name == "punchy":
        r, g, b = _saturate(r, g, b, 1.45)
        r, g, b = _contrast_rgb(r, g, b, 0.5)
        r, g, b = (_pow01(r, 0.96), _pow01(g, 0.96), _pow01(b, 0.96))
    elif name == "pastel":
        r, g, b = _saturate(r, g, b, 0.55)
        r, g, b = (_pow01(r, 0.86), _pow01(g, 0.86), _pow01(b, 0.86))
        r, g, b = (r + (1.0 - r) * 0.16, g + (1.0 - g) * 0.16, b + (1.0 - b) * 0.16)
        r, g, b = _split_tone(r, g, b, (0.03, -0.01, 0.05), (0.06, 0.01, 0.03), 0.45)
    elif name == "night":
        r, g, b = (_pow01(r, 1.35) * 0.86, _pow01(g, 1.32) * 0.88, _pow01(b, 1.22) * 0.98)
        r, g, b = _saturate(r, g, b, 0.8)
        r, g, b = _split_tone(r, g, b, (-0.03, 0.01, 0.08), (-0.02, 0.04, 0.05), 0.6)
    elif name == "day-for-night":
        y = _s_curve(_luma(r, g, b), 0.35) * 0.58
        # blu lunare dominante, con un filo del colore originale nelle alte luci
        r, g, b = (y * 0.55 + r * y * 0.08, y * 0.78 + g * y * 0.05,
                   y * 1.18 + 0.02)
    elif name == "infrared-bn":
        ir = 0.52 * r + 0.26 * g + 0.22 * b + 0.42 * max(r - g, 0.0) \
            + 0.18 * max(g - b, 0.0)
        y = _s_curve(_clamp01(ir), 0.3)
        r = g = b = _lift_gain(y, 0.02, 0.96)
    elif name == "bleach":
        y = _luma(r, g, b)
        keep = 0.62 - 0.38 * y          # alte luci piu' desaturate (argento)
        r, g, b = (y + (r - y) * keep, y + (g - y) * keep, y + (b - y) * keep)
        r, g, b = _contrast_rgb(r, g, b, 0.55)
        r, g, b = (_lift_gain(r, 0.02, 0.97), _lift_gain(g, 0.02, 0.97),
                   _lift_gain(b, 0.02, 0.97))
    elif name == "variante":
        p = params or {}
        r, g, b = _contrast_rgb(r, g, b, p.get("contrast", 0.3))
        r, g, b = _saturate(r, g, b, p.get("saturation", 1.0))
        lift = p.get("lift", 0.0)
        r, g, b = (_lift_gain(r, lift, 1.0 - lift), _lift_gain(g, lift, 1.0 - lift),
                   _lift_gain(b, lift, 1.0 - lift))
        r, g, b = _split_tone(r, g, b, p.get("shadow", (0, 0, 0)),
                               p.get("highlight", (0, 0, 0)), 0.5)
    else:
        raise ValueError(f"LUT sconosciuta: {name}")
    return _clamp01(r), _clamp01(g), _clamp01(b)


LUT_NAMES = [
    "cinema-teal-soft", "cinema-contrast", "anime-cel", "bn-puro", "bn-soft",
    "vhs", "film-35mm", "noir", "sepia-warm", "duotone-grigio", "faded",
    "punchy", "pastel", "night", "day-for-night", "infrared-bn", "bleach",
]
LUT_SIZE = 33


def _lut_header(name: str) -> str:
    return (
        f'TITLE "{name}"\n'
        "# VTool asset pack - LUT originale generata da formula (licenza MIT)\n"
        f"LUT_3D_SIZE {LUT_SIZE}\n"
        "DOMAIN_MIN 0.0 0.0 0.0\n"
        "DOMAIN_MAX 1.0 1.0 1.0\n"
    )


def _lut_est_bytes(name: str) -> int:
    # ogni riga dati: "0.0000 0.0000 0.0000\n" = 21 byte esatti
    return len(_lut_header(name).encode("utf-8")) + LUT_SIZE ** 3 * 21


def _lut_bytes(name: str, params=None) -> bytes:
    axis = [i / (LUT_SIZE - 1) for i in range(LUT_SIZE)]
    lines = [_lut_header(name)]
    append = lines.append
    for b in axis:
        for g in axis:
            for r in axis:
                ro, go, bo = _lut_transform(name, r, g, b, params)
                append(f"{ro:.4f} {go:.4f} {bo:.4f}\n")
    return "".join(lines).encode("utf-8")


def _lut_specs(seed: int):
    specs = []
    for i, name in enumerate(LUT_NAMES):
        specs.append(AssetSpec(
            path=f"luts/{name}.cube", category="lut",
            tags=["lut", "cube-33", name], kind="lut", name=name,
            est_bytes=_lut_est_bytes(name), seed=seed + i,
            params={"lut": name},
        ))
    return specs


def _lut_variant_spec(index: int, seed: int):
    """LUT di riempimento: sweep deterministico contrasto/saturazione/lift."""
    contrasts = [0.15, 0.3, 0.45, 0.6, -0.15]
    saturations = [0.7, 0.9, 1.1, 1.3, 0.0]
    lifts = [0.0, 0.04, 0.09]
    splits = [((0, 0, 0), (0, 0, 0)),
              ((-0.03, 0.04, 0.06), (0.06, 0.02, -0.03)),
              ((0.05, 0.0, -0.02), (-0.02, 0.03, 0.05))]
    c = contrasts[index % len(contrasts)]
    s = saturations[(index // len(contrasts)) % len(saturations)]
    lift = lifts[(index // 25) % len(lifts)]
    shadow, highlight = splits[(index // 75) % len(splits)]
    name = f"variante-c{int(c * 100):+04d}-s{int(s * 100):03d}-l{int(lift * 100):02d}-{index:03d}"
    params = {"lut": "variante", "contrast": c, "saturation": s, "lift": lift,
              "shadow": shadow, "highlight": highlight}
    return AssetSpec(
        path=f"luts/{name}.cube", category="lut",
        tags=["lut", "cube-33", "variante", f"contrasto:{c}", f"saturazione:{s}"],
        kind="lut", name=name, est_bytes=_lut_est_bytes(name),
        seed=seed + 5000 + index, params=params,
    )


# --------------------------------------------------------------------------
# Preset effetti e titoli (JSON)
# --------------------------------------------------------------------------

# (nome, categoria, [(kind, params), ...], tag)
EFFECT_PRESETS = [
    ("glow", "luce", [("glow", {"threshold": 0.62, "radius_px": 42, "intensity": 0.75})], ["bloom", "luce"]),
    ("glitch", "distorsione", [("rgb-shift", {"offset_px": 14, "angle_deg": 0}),
                               ("block-displace", {"block_px": 48, "amount": 0.55, "seed": 7}),
                               ("scanline", {"density": 0.35, "opacity": 0.4})], ["digitale", "errore"]),
    ("vhs", "retro", [("chroma-bleed", {"amount": 0.6}), ("scanline", {"density": 0.5, "opacity": 0.45}),
                      ("tracking-noise", {"band_height": 0.06, "intensity": 0.7}),
                      ("grain", {"amount": 0.28, "size_px": 2})], ["analogico", "retro"]),
    ("grain", "texture", [("grain", {"amount": 0.34, "size_px": 1, "monochrome": True})], ["pellicola", "grana"]),
    ("anime-cel", "stile", [("posterize", {"levels": 7, "softness": 0.45}),
                            ("edge-ink", {"strength": 0.65, "width_px": 2}),
                            ("saturation", {"amount": 1.3})], ["anime", "cel"]),
    ("noir", "colore", [("lut", {"name": "noir", "mix": 1.0}),
                        ("vignette", {"strength": 0.72, "feather": 0.55})], ["bn", "cinema"]),
    ("dream", "luce", [("blur", {"radius_px": 18}), ("glow", {"threshold": 0.45, "radius_px": 80, "intensity": 0.55}),
                       ("lift", {"blacks": 0.08})], ["morbido", "onirico"]),
    ("shake", "movimento", [("camera-shake", {"amplitude_px": 16, "frequency_hz": 9, "decay_s": 0.6})], ["camera", "impatto"]),
    ("zoom-punch", "movimento", [("scale-punch", {"from": 1.0, "to": 1.22, "duration_s": 0.18, "easing": "ease-out"}),
                                 ("motion-blur", {"samples": 8, "shutter_deg": 180})], ["zoom", "impatto"]),
    ("flash", "transizione", [("flash", {"color": "#ffffff", "peak": 1.0, "duration_s": 0.22}),
                              ("glow", {"threshold": 0.7, "radius_px": 60, "intensity": 0.4})], ["lampo", "taglio"]),
    ("letterbox", "formato", [("letterbox", {"aspect": "2.39:1", "animate_s": 0.8, "color": "#000000"})], ["cinema", "barre"]),
    ("vignette-forte", "luce", [("vignette", {"strength": 0.88, "feather": 0.38, "roundness": 1.1})], ["vignettatura", "bn"]),
    ("chroma-clean", "colore", [("chroma-denoise", {"strength": 0.7}),
                                ("saturation", {"amount": 1.06}),
                                ("sharpen", {"amount": 0.35, "radius_px": 2})], ["pulizia", "colore"]),
    ("shadow-pop", "colore", [("curves", {"shadows": -0.12, "midtones": 0.04, "highlights": 0.08}),
                              ("clarity", {"amount": 0.45, "radius_px": 24})], ["contrasto", "ombre"]),
    ("echo-trail", "movimento", [("echo", {"frames": 6, "decay": 0.55, "blend": "screen"})], ["scia", "fantasma"]),
    ("mosaic-reveal", "transizione", [("mosaic", {"block_px_from": 96, "block_px_to": 1, "duration_s": 0.9})], ["pixel", "rivelazione"]),
    ("gradient-wipe", "transizione", [("gradient-wipe", {"angle_deg": 35, "softness": 0.35, "duration_s": 0.7})], ["tendina", "gradiente"]),
    ("block-dissolve", "transizione", [("block-dissolve", {"block_px": 64, "randomness": 0.8, "seed": 11, "duration_s": 0.8})], ["dissolvenza", "blocchi"]),
    ("cartoon", "stile", [("posterize", {"levels": 6, "softness": 0.3}),
                          ("edge-ink", {"strength": 0.8, "width_px": 3}),
                          ("saturation", {"amount": 1.22})], ["cartone", "contorni"]),
    ("caustics", "luce", [("caustics", {"scale": 1.4, "speed": 0.6, "intensity": 0.5, "blend": "screen"})], ["acqua", "luce"]),
    ("light-leak", "luce", [("overlay", {"texture": "light-leak-caldo", "blend": "screen", "opacity": 0.75}),
                            ("grain", {"amount": 0.16, "size_px": 1})], ["pellicola", "luce"]),
    ("halftone-retino", "stile", [("halftone", {"cell_px": 14, "angle_deg": 15, "contrast": 1.15})], ["retino", "manga", "bn"]),
    ("day-for-night", "colore", [("lut", {"name": "day-for-night", "mix": 0.92}),
                                 ("vignette", {"strength": 0.5, "feather": 0.6})], ["notte", "cinema"]),
    ("slow-zoom", "movimento", [("scale", {"from": 1.0, "to": 1.12, "duration_s": 6.0, "easing": "linear"}),
                                ("stabilize", {"strength": 0.5})], ["zoom", "lento"]),
]


def _effect_preset_specs(seed: int):
    specs = []
    for i, (name, category, effects, tags) in enumerate(EFFECT_PRESETS):
        obj = {
            "name": name,
            "category": category,
            "effects": [{"kind": k, "params": p} for k, p in effects],
            "tags": tags,
        }
        data = _json_bytes(obj)
        specs.append(AssetSpec(
            path=f"presets/effetti/{name}.json", category="preset-effetti",
            tags=["preset", category] + tags[:2], kind="preset", name=name,
            est_bytes=len(data), seed=seed + 100 + i, content=data,
        ))
    return specs


# (nome, font OFL suggerito, size, weight, color, stroke, shadow, anim in/out, durata, posizione)
TITLE_PRESETS = [
    ("lower-third-news", "Inter", 44, 700, "#ffffff", {"width_px": 0, "color": "#000000"},
     {"offset_px": [0, 3], "blur_px": 8, "opacity": 0.55}, "slide-left", "fade", 0.45, "bottom-left"),
    ("lower-third-gaming", "Oswald", 52, 700, "#ffffff", {"width_px": 3, "color": "#111111"},
     {"offset_px": [4, 4], "blur_px": 0, "opacity": 0.8}, "pop", "slide-down", 0.3, "bottom-left"),
    ("lower-third-wedding", "Playfair Display", 46, 500, "#fdf8ee", {"width_px": 0, "color": "#000000"},
     {"offset_px": [0, 2], "blur_px": 12, "opacity": 0.4}, "fade-up", "fade", 0.9, "bottom-center"),
    ("intro-grande", "Montserrat", 120, 800, "#ffffff", {"width_px": 0, "color": "#000000"},
     {"offset_px": [0, 6], "blur_px": 24, "opacity": 0.6}, "scale-in", "fade", 0.8, "center"),
    ("crediti", "Inter", 34, 400, "#f2f2f2", {"width_px": 0, "color": "#000000"},
     {"offset_px": [0, 2], "blur_px": 6, "opacity": 0.5}, "scroll-up", "scroll-up", 12.0, "center"),
    ("sottotitolo-karaoke", "Montserrat", 48, 700, "#ffffff", {"width_px": 4, "color": "#000000"},
     {"offset_px": [0, 3], "blur_px": 4, "opacity": 0.7}, "karaoke-fill", "fade", 0.15, "bottom-center"),
    ("titolo-anime", "Bebas Neue", 96, 400, "#ffffff", {"width_px": 5, "color": "#101010"},
     {"offset_px": [6, 6], "blur_px": 0, "opacity": 0.85}, "slam", "fade", 0.35, "center"),
    ("titolo-glitch", "JetBrains Mono", 72, 700, "#f5f5f5", {"width_px": 0, "color": "#000000"},
     {"offset_px": [-4, 0], "blur_px": 0, "opacity": 0.6}, "glitch-in", "glitch-out", 0.4, "center"),
    ("minimal", "Inter", 40, 300, "#111111", {"width_px": 0, "color": "#ffffff"},
     {"offset_px": [0, 0], "blur_px": 0, "opacity": 0.0}, "fade", "fade", 0.6, "bottom-left"),
    ("serif-cinema", "Playfair Display", 84, 600, "#f7f2e7", {"width_px": 0, "color": "#000000"},
     {"offset_px": [0, 4], "blur_px": 18, "opacity": 0.65}, "fade", "fade", 1.4, "center"),
    ("mono-terminale", "JetBrains Mono", 42, 500, "#e8e8e8", {"width_px": 0, "color": "#000000"},
     {"offset_px": [0, 0], "blur_px": 0, "opacity": 0.0}, "typewriter", "fade", 1.2, "top-left"),
    ("sport", "Oswald", 88, 700, "#ffffff", {"width_px": 2, "color": "#0a0a0a"},
     {"offset_px": [5, 5], "blur_px": 0, "opacity": 0.75}, "slide-right-skew", "slide-left", 0.35, "bottom-right"),
    ("documentario", "Montserrat", 46, 500, "#ffffff", {"width_px": 0, "color": "#000000"},
     {"offset_px": [0, 3], "blur_px": 10, "opacity": 0.55}, "fade-up", "fade", 0.8, "bottom-left"),
    ("titolo-bn-editoriale", "Playfair Display", 104, 700, "#0d0d0d", {"width_px": 0, "color": "#ffffff"},
     {"offset_px": [0, 0], "blur_px": 0, "opacity": 0.0}, "mask-reveal", "fade", 0.9, "center"),
]


def _title_preset_specs(seed: int):
    specs = []
    for i, (name, font, size, weight, color, stroke, shadow,
            anim_in, anim_out, duration, position) in enumerate(TITLE_PRESETS):
        obj = {
            "name": name,
            "font_family_suggestion": font,
            "font_license_note": "Famiglia OFL suggerita; font non incluso nel pack.",
            "size": size,
            "weight": weight,
            "color": color,
            "stroke": stroke,
            "shadow": shadow,
            "animation": {"in": anim_in, "out": anim_out, "duration_s": duration},
            "position": position,
        }
        data = _json_bytes(obj)
        specs.append(AssetSpec(
            path=f"presets/titoli/{name}.json", category="preset-titoli",
            tags=["titolo", font.lower().replace(" ", "-"), position],
            kind="title", name=name, est_bytes=len(data),
            seed=seed + 200 + i, content=data,
        ))
    return specs


# --------------------------------------------------------------------------
# Template di progetto .vtoolproj
# --------------------------------------------------------------------------

# (slug, nome, categoria, titolo esempio, sottotitolo esempio, effetto, durata s)
TEMPLATES = [
    ("intro", "Intro canale", "intro", "IL MIO CANALE", "Nuovi video ogni settimana", "zoom-punch", 6),
    ("lower-third", "Lower third intervista", "lower-third", "Mario Rossi", "Regista e montatore", "glow", 8),
    ("anime-cel", "Scena anime cel", "anime-cel", "Capitolo 1", "La chiave sparita", "anime-cel", 10),
    ("glitch", "Intro glitch", "glitch", "SEGNALE PERSO", "errore 404 - riprova", "glitch", 5),
    ("wedding", "Film matrimonio", "wedding", "Giulia & Marco", "Il nostro giorno", "dream", 12),
    ("gaming", "Clip gaming", "gaming", "VITTORIA!", "Partita classificata - highlights", "shake", 9),
    ("news", "Servizio news", "news", "ULTIM'ORA", "Servizio dalla redazione", "chroma-clean", 15),
    ("documentario", "Documentario", "documentario", "Le coste del Sud", "Un viaggio in tre atti", "slow-zoom", 20),
]


def _project_obj(name, category, title, subtitle, effect, duration, media=None):
    if media:
        clips = [
            {"name": f"Scena {i + 1}", "kind": "video", "start": i * 4,
             "duration": 4, "source": src,
             "effects": [{"kind": "scale", "params": {"from": 1.0, "to": 1.06,
                                                       "duration_s": 4}}]}
            for i, src in enumerate(media)
        ]
        duration = 4 * len(media)
    else:
        clips = [
            {"name": "Sfondo (sostituisci con la tua clip)", "kind": "video",
             "start": 0, "duration": duration,
             "effects": [{"kind": "preset", "params": {"name": effect}}]},
        ]
    return {
        "format": "vtoolproj",
        "version": 1,
        "name": name,
        "category": category,
        "fps": 25,
        "width": 1920,
        "height": 1080,
        "notes": "Template di partenza VTool: sostituisci media e testi con i tuoi.",
        "tracks": [
            {"name": "Video", "kind": "video", "clips": clips},
            {"name": "Titoli", "kind": "title", "clips": [
                {"name": "Titolo principale", "kind": "title", "start": 0.5,
                 "duration": max(duration - 1.5, 1), "text": title,
                 "effects": [{"kind": "preset", "params": {"name": effect}}]},
                {"name": "Sottotitolo", "kind": "title", "start": 1.2,
                 "duration": max(duration - 2.2, 1), "text": subtitle},
            ]},
            {"name": "Audio", "kind": "audio", "clips": [
                {"name": "Musica di sottofondo (aggiungi la tua traccia)",
                 "kind": "audio", "start": 0, "duration": duration,
                 "effects": [{"kind": "fade", "params": {"in_s": 0.5, "out_s": 1.0}}]},
            ]},
        ],
        "markers": [
            {"time": 0, "label": "Inizio"},
            {"time": round(duration / 2, 2), "label": "Meta'"},
            {"time": duration, "label": "Fine"},
        ],
    }


def _template_specs(seed: int):
    specs = []
    for i, (slug, name, category, title, subtitle, effect, duration) in enumerate(TEMPLATES):
        obj = _project_obj(name, category, title, subtitle, effect, duration)
        data = _json_bytes(obj)
        specs.append(AssetSpec(
            path=f"templates/{slug}.vtoolproj", category="template-progetto",
            tags=["template-di-partenza", category, "vtoolproj"],
            kind="template", name=slug, est_bytes=len(data),
            seed=seed + 300 + i, content=data,
        ))
    return specs


# --------------------------------------------------------------------------
# Primitive PNG in streaming (zlib/struct, righe una alla volta)
# --------------------------------------------------------------------------

def _png_chunk(fh, hasher, chunk_type: bytes, data: bytes) -> int:
    chunk = struct.pack(">I", len(data)) + chunk_type + data
    chunk += struct.pack(">I", binascii.crc32(chunk_type + data) & 0xFFFFFFFF)
    fh.write(chunk)
    hasher.update(chunk)
    return len(chunk)


_diff_cache: dict = {}


def _diff_bytes(row: bytes, prev: bytes) -> bytes:
    """(row - prev) mod 256 byte per byte, via lane da 16 bit in un intero.

    Ogni lane vale row+256-prev (1..511): nessun prestito tra lane, la
    maschera finale tiene il byte basso, cioe' la differenza modulo 256.
    """
    n = len(row)
    cached = _diff_cache.get(n)
    if cached is None:
        bias = int.from_bytes(b"\x00\x01" * n, "little")
        mask = int.from_bytes(b"\xff\x00" * n, "little")
        cached = (bias, mask)
        _diff_cache[n] = cached
    bias, mask = cached
    value = (_lanes(row) + bias - _lanes(prev)) & mask
    return value.to_bytes(2 * n, "little")[0::2]


def _write_png(path: Path, width: int, height: int, channels: int, rows,
               png_filter: str = "none"):
    """Scrive un PNG 8-bit consumando `rows` in streaming. Ritorna (byte, sha256).

    png_filter: "none" per il rumore (filtrare peggiora), "up"/"sub" per
    gradienti e value noise, dove righe/pixel vicini quasi uguali diventano
    differenze piccole e molto comprimibili.
    """
    color_type = {1: 0, 3: 2, 4: 6}[channels]
    filter_byte = {"none": b"\x00", "sub": b"\x01", "up": b"\x02"}[png_filter]
    hasher = hashlib.sha256()
    total = 0
    compressor = zlib.compressobj(6, zlib.DEFLATED, 15)
    with open(path, "wb") as fh:
        signature = b"\x89PNG\r\n\x1a\n"
        fh.write(signature)
        hasher.update(signature)
        total += len(signature)
        ihdr = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
        total += _png_chunk(fh, hasher, b"IHDR", ihdr)
        expected = width * channels
        pending = bytearray()
        count = 0
        prev_row = bytes(expected)
        for row in rows:
            row = bytes(row)
            if len(row) != expected:
                raise ValueError(f"riga PNG di {len(row)} byte, attesi {expected}")
            if png_filter == "up":
                filtered = _diff_bytes(row, prev_row)
            elif png_filter == "sub":
                filtered = _diff_bytes(row, bytes(channels) + row[:-channels])
            else:
                filtered = row
            prev_row = row
            pending += compressor.compress(filter_byte + filtered)
            count += 1
            if len(pending) >= 262144:
                total += _png_chunk(fh, hasher, b"IDAT", bytes(pending))
                pending.clear()
        if count != height:
            raise ValueError(f"righe PNG {count}, attese {height}")
        pending += compressor.flush()
        if pending:
            total += _png_chunk(fh, hasher, b"IDAT", bytes(pending))
        total += _png_chunk(fh, hasher, b"IEND", b"")
    return total, hasher.hexdigest()


# --- tabelle di traduzione byte->byte (veloci, in C) -----------------------

_table_cache: dict = {}


def _table_from_func(key, fn) -> bytes:
    table = _table_cache.get(key)
    if table is None:
        table = bytes(_clamp255(fn(i)) for i in range(256))
        _table_cache[key] = table
    return table


def _noise_table(mean: float, sigma: float) -> bytes:
    """Mappa byte uniformi su una distribuzione circa gaussiana (quantili)."""
    key = ("noise", round(mean, 1), round(sigma, 1))
    if key not in _table_cache:
        dist = statistics.NormalDist()
        _table_cache[key] = bytes(
            _clamp255(mean + sigma * dist.inv_cdf((i + 0.5) / 256.0))
            for i in range(256)
        )
    return _table_cache[key]


def _scale_table(factor: float, offset: float = 0.0) -> bytes:
    key = ("scale", round(factor * 128), round(offset))
    return _table_from_func(key, lambda i: i * factor + offset)


def _contrast_table(mean: float, gain: float) -> bytes:
    key = ("contrast", round(mean), round(gain * 32))
    return _table_from_func(key, lambda i: mean + (i - 128) * gain)


def _expand_repeat(row: bytes, factor: int, width: int) -> bytes:
    """Ripete ogni byte `factor` volte (slice assignment, in C)."""
    if factor == 1:
        return row[:width]
    out = bytearray(width)
    for i in range(factor):
        n = len(range(i, width, factor))
        out[i::factor] = row[:n]
    return bytes(out)


def _interleave(channels_rows) -> bytes:
    """Interlaccia 3 o 4 righe canale in una riga RGB/RGBA."""
    width = len(channels_rows[0])
    out = bytearray(width * len(channels_rows))
    for i, row in enumerate(channels_rows):
        out[i::len(channels_rows)] = row
    return bytes(out)


# --- value noise multi-ottava con interpolazione bilineare vettorizzata ----
# Trucco: ogni byte viene espanso in una lane da 16 bit dentro un intero
# Python; somme/prodotti per piccoli coefficienti non sconfinano nella lane
# vicina, quindi blend e medie di un'intera riga sono operazioni in C.

def _lanes(row: bytes) -> int:
    buf = bytearray(2 * len(row))
    buf[0::2] = row
    return int.from_bytes(buf, "little")


def _unlanes(value: int, width: int) -> bytes:
    mask = int.from_bytes(b"\xff\x00" * width, "little")
    return (value & mask).to_bytes(2 * width, "little")[0::2]


def _blend_bytes(a: bytes, b: bytes, k: int, den: int) -> bytes:
    """(a*(den-k) + b*k)/den byte per byte; den potenza di due <= 256."""
    if k <= 0:
        return a
    if k >= den:
        return b
    shift = den.bit_length() - 1
    return _unlanes((_lanes(a) * (den - k) + _lanes(b) * k) >> shift, len(a))


def _h_upscale_grid(grid, width: int, cell: int):
    """Interpola orizzontalmente le righe di griglia fino a `width` pixel."""
    out_rows = []
    for grow in grid:
        row = bytearray(width)
        a, b = grow[:-1], grow[1:]
        for f in range(cell):
            if f >= width:
                break
            segment = a if f == 0 else _blend_bytes(a, b, f, cell)
            n = len(range(f, width, cell))
            row[f::cell] = segment[:n]
        out_rows.append(bytes(row))
    return out_rows


def _value_noise_rows(width, height, rng, octaves, table=None):
    """Value noise multi-ottava. octaves: [(cell, peso), ...], pesi sommano 128.

    Precalcola solo le griglie piccole e le loro righe interpolate
    orizzontalmente (pochi MB al massimo), poi emette una riga alla volta.
    """
    grid_table = _noise_table(128, 40)
    prepared = []
    for cell, weight in octaves:
        gw = width // cell + 2
        gh = height // cell + 2
        grid = [rng.randbytes(gw).translate(grid_table) for _ in range(gh)]
        prepared.append((cell, weight, _h_upscale_grid(grid, width, cell)))
    for y in range(height):
        acc = 0
        for cell, weight, hgrid in prepared:
            gy, frac = divmod(y, cell)
            row = _blend_bytes(hgrid[gy], hgrid[gy + 1], frac, cell)
            acc += _lanes(row) * weight
        out = _unlanes(acc >> 7, width)
        if table is not None:
            out = out.translate(table)
        yield out


# --- palette (per tinte e gradient mesh) ------------------------------------

# nome -> stop [(posizione 0..255, (r, g, b)), ...]
PALETTES = [
    ("bn", [(0, (8, 8, 8)), (128, (128, 128, 128)), (255, (248, 248, 248))]),
    ("caldo", [(0, (24, 10, 6)), (110, (146, 72, 34)), (200, (232, 164, 92)), (255, (255, 238, 214))]),
    ("freddo", [(0, (6, 12, 28)), (110, (34, 78, 128)), (200, (120, 186, 224)), (255, (240, 250, 255))]),
    ("tramonto", [(0, (18, 10, 38)), (90, (128, 44, 84)), (170, (236, 110, 62)), (255, (255, 214, 140))]),
    ("notte", [(0, (4, 6, 16)), (120, (26, 44, 84)), (255, (196, 220, 248))]),
    ("seppia", [(0, (26, 18, 10)), (128, (150, 116, 78)), (255, (246, 232, 204))]),
]


def _palette_tables(palette_index: int):
    name, stops = PALETTES[palette_index % len(PALETTES)]
    key = ("palette", name)
    if key not in _table_cache:
        tables = []
        for ch in range(3):
            values = []
            for i in range(256):
                for (p0, c0), (p1, c1) in zip(stops, stops[1:]):
                    if p0 <= i <= p1:
                        t = 0.0 if p1 == p0 else (i - p0) / (p1 - p0)
                        values.append(_clamp255(c0[ch] + (c1[ch] - c0[ch]) * t))
                        break
                else:
                    values.append(stops[-1][1][ch])
            tables.append(bytes(values))
        _table_cache[key] = tuple(tables)
    return _table_cache[key]


def _tint_rows(gray_rows, palette_index: int):
    tables = _palette_tables(palette_index)
    for row in gray_rows:
        yield _interleave([row.translate(t) for t in tables])


# --------------------------------------------------------------------------
# Generatori texture procedurali (righe in streaming)
# --------------------------------------------------------------------------

def _noise_rows(width, height, rng, mean, sigma):
    table = _noise_table(mean, sigma)
    for _ in range(height):
        yield rng.randbytes(width).translate(table)


def _gauss_profile(width, center, sigma, peak=255.0):
    return bytes(
        _clamp255(peak * math.exp(-((x - center) ** 2) / (2.0 * sigma * sigma)))
        for x in range(width)
    )


def _light_leak_rows(width, height, rng, palette_index):
    tables = _palette_tables(palette_index)
    cx = width * rng.uniform(0.15, 0.85)
    cy = height * rng.uniform(0.1, 0.9)
    sx = width * rng.uniform(0.13, 0.22)
    sy = height * rng.uniform(0.18, 0.32)
    cx2 = width - cx
    profile = bytes(
        _clamp255(195 * math.exp(-((x - cx) ** 2) / (2 * sx * sx))
                   + 60 * math.exp(-((x - cx2) ** 2) / (2 * (sx * 0.7) ** 2)))
        for x in range(width)
    )
    # colore della palette scalato dall'intensita': sfondo nero per screen
    color = tuple(t[235] for t in tables)
    channel_profiles = [profile.translate(_scale_table(c / 255.0)) for c in color]
    for y in range(height):
        fy = math.exp(-((y - cy) ** 2) / (2 * sy * sy))
        table = _scale_table(fy)
        yield _interleave([p.translate(table) for p in channel_profiles])


SKY_SCHEMES = [
    # (nome, alto, orizzonte, basso, sole)
    ("alba", (64, 84, 128), (238, 168, 110), (250, 206, 150), (255, 226, 170)),
    ("giorno", (58, 118, 196), (168, 206, 238), (224, 240, 250), (255, 252, 235)),
    ("tramonto", (42, 38, 86), (232, 104, 62), (250, 178, 96), (255, 196, 120)),
    ("notte", (6, 10, 30), (28, 44, 84), (52, 72, 112), (232, 240, 252)),
    ("bn", (70, 70, 70), (170, 170, 170), (226, 226, 226), (250, 250, 250)),
]


def _sky_rows(width, height, rng, scheme_index):
    _name, top, horizon, bottom, sun = SKY_SCHEMES[scheme_index % len(SKY_SCHEMES)]
    sun_x = width * rng.uniform(0.2, 0.8)
    sun_y = height * rng.uniform(0.35, 0.62)
    glow = _gauss_profile(width, sun_x, width * 0.16)
    sy = height * 0.22
    for y in range(height):
        t = y / max(height - 1, 1)
        if t < 0.62:
            k = t / 0.62
            base = tuple(top[c] + (horizon[c] - top[c]) * k for c in range(3))
        else:
            k = (t - 0.62) / 0.38
            base = tuple(horizon[c] + (bottom[c] - horizon[c]) * k for c in range(3))
        fy = math.exp(-((y - sun_y) ** 2) / (2 * sy * sy))
        rows = []
        for c in range(3):
            amp = sun[c] * fy / 255.0
            table = _table_from_func(
                ("sky", round(base[c] / 4), round(amp * 64)),
                lambda i, b=base[c], a=amp: b + i * a)
            rows.append(glow.translate(table))
        yield _interleave(rows)


def _vignette_rows(width, height, rng):
    """RGBA: nero con alfa crescente verso i bordi (overlay normale)."""
    strength = rng.uniform(0.85, 1.0)
    cx = width / 2.0
    profile = bytes(
        _clamp255(255 * strength * max(0.0, (abs(x - cx) / cx - 0.32) / 0.68) ** 2)
        for x in range(width)
    )
    zero = bytes(width)
    cy = height / 2.0
    for y in range(height):
        ay = 255 * strength * max(0.0, (abs(y - cy) / cy - 0.32) / 0.68) ** 2
        alpha = profile.translate(_scale_table(1.0, ay))
        yield _interleave([zero, zero, zero, alpha])


def _bokeh_rows(width, height, rng, palette_index, gray=False, count=None,
                bg=(0, 0, 0), radius_range=(0.03, 0.14)):
    tables = _palette_tables(palette_index)
    # colori campione dalla palette
    samples = []
    for pos in (150, 190, 220, 245, 255):
        samples.append(tuple(t[pos] for t in tables))
    if gray:
        samples = [(v, v, v) for v in (120, 170, 210, 240, 255)]
    n = count or max(18, width * height // 260000)
    circles = []
    for _ in range(n):
        circles.append((
            rng.uniform(0, width), rng.uniform(0, height),
            min(width, height) * rng.uniform(*radius_range),
            samples[rng.randrange(len(samples))],
            rng.uniform(0.35, 1.0),
        ))
    bg_row = bytes(bg) * width
    for y in range(height):
        row = bytearray(bg_row)
        for cx, cy, radius, color, alpha in circles:
            dy = y - cy
            if abs(dy) >= radius:
                continue
            chord = math.sqrt(radius * radius - dy * dy)
            for frac, level in ((1.0, 0.22), (0.78, 0.5), (0.52, 0.9)):
                half = chord * frac
                x0 = max(0, int(cx - half))
                x1 = min(width, int(cx + half))
                if x1 <= x0:
                    continue
                seg_color = bytes(
                    _clamp255(bg[c] + (color[c] - bg[c]) * level * alpha)
                    for c in range(3)
                )
                row[x0 * 3:x1 * 3] = seg_color * (x1 - x0)
        yield bytes(row)


def _vhs_rows(width, height, rng):
    noise = _noise_table(128, 17)
    noise_strong = _noise_table(128, 32)
    band_y = rng.randrange(max(1, height - height // 12))
    band_h = max(4, height // 16)
    shift = max(4, width // 60)
    tables = {}
    for parity in (0, 1):
        factor = 0.6 if parity else 1.0
        tables[parity] = tuple(
            _table_from_func(("vhs", parity, c),
                             lambda i, f=factor, c=c:
                             i * f * (1.06, 0.95, 1.1)[c] + (6, 0, 12)[c] * f)
            for c in range(3)
        )
    bright = _scale_table(1.35, 18)
    for y in range(height):
        table = noise_strong if y > height * 0.96 else noise
        row = rng.randbytes(width).translate(table)
        if band_y <= y < band_y + band_h:
            row = (row[shift:] + row[:shift]).translate(bright)
        chan = tables[y % 2]
        yield _interleave([row.translate(t) for t in chan])


def _dust_rows(width, height, rng):
    scratches = []
    for _ in range(max(4, width // 320)):
        scratches.append((rng.randrange(width), rng.randrange(height),
                          rng.randrange(height // 4, height + 1),
                          rng.randint(90, 220)))
    density = max(6, width // 48)
    for y in range(height):
        row = bytearray(width)
        for _ in range(density):
            x = rng.randrange(width)
            row[x] = rng.randint(70, 255)
            if x + 1 < width and rng.random() < 0.4:
                row[x + 1] = rng.randint(50, 180)
        for sx, y0, length, bright in scratches:
            if y0 <= y < y0 + length:
                row[sx] = bright
                if sx + 1 < width:
                    row[sx + 1] = bright // 2
        yield bytes(row)


def _halftone_rows(width, height, rng):
    cell = max(8, min(20, width // 200 or 8))
    angle_shift = rng.choice((0, cell // 3, cell // 2))
    templates = {}
    cells_x = (width + cell - 1) // cell
    for y in range(height):
        dy = y % cell
        parts = []
        shift = angle_shift if (y // cell) % 2 else 0
        for cx in range(cells_x):
            grad = 0.72 * (cx / max(cells_x - 1, 1)) + 0.28 * (y / max(height - 1, 1))
            level = int(grad * 8.99)
            key = (level, dy, shift)
            seg = templates.get(key)
            if seg is None:
                radius = (level / 8.0) * cell * 0.52
                seg = bytes(
                    0 if (dx - cell / 2 + shift) ** 2 + (dy - cell / 2) ** 2
                    <= radius * radius else 255
                    for dx in range(cell)
                )
                templates[key] = seg
            parts.append(seg)
        yield b"".join(parts)[:width]


def _metal_rows(width, height, rng, vertical=False):
    seg_len = max(48, width // 30)
    n_seg = (width + seg_len - 1) // seg_len
    column_bases = [128 + rng.randint(-16, 16) for _ in range(n_seg)]
    tables = {}

    def table_for(base):
        if base not in tables:
            tables[base] = _table_from_func(
                ("metal", base), lambda i, b=base: b + (i - 128) // 6)
        return tables[base]

    for _y in range(height):
        row_base = 128 + int(rng.gauss(0, 13))
        parts = []
        for s in range(n_seg):
            actual = min(seg_len, width - s * seg_len)
            if vertical:
                base = _clamp255(column_bases[s] + rng.randint(-4, 4))
            else:
                base = _clamp255(row_base + rng.randint(-9, 9))
            noise = rng.randbytes((actual + 3) // 4).translate(table_for(base))
            parts.append(_expand_repeat(noise, 4, actual))
        yield b"".join(parts)


def _stars_rows(width, height, rng, palette_index):
    tables = _palette_tables(palette_index)
    stars = {}
    n = max(120, width * height // 4200)
    for _ in range(n):
        y = rng.randrange(height)
        stars.setdefault(y, []).append(
            (rng.randrange(width), rng.randint(120, 255), rng.random() < 0.18))
    band_cx0, band_cx1 = width * rng.uniform(0.1, 0.35), width * rng.uniform(0.6, 0.9)
    for y in range(height):
        t = y / max(height - 1, 1)
        base = tuple(_clamp255(tables[c][int(14 + 26 * t)]) for c in range(3))
        row = bytearray(bytes(base) * width)
        # fascia lattea tenue diagonale
        cx = band_cx0 + (band_cx1 - band_cx0) * t
        half = width * 0.16
        x0, x1 = max(0, int(cx - half)), min(width, int(cx + half))
        if x1 > x0:
            glow = bytes(_clamp255(base[c] + 16) for c in range(3))
            row[x0 * 3:x1 * 3] = glow * (x1 - x0)
        for x, bright, big in stars.get(y, ()):
            row[x * 3:x * 3 + 3] = bytes((bright, bright, _clamp255(bright * 1.05)))
            if big and x + 1 < width:
                row[(x + 1) * 3:(x + 1) * 3 + 3] = bytes((bright // 2,) * 3)
        yield bytes(row)


def _rain_rows(width, height, rng, palette_index):
    tables = _palette_tables(palette_index)
    points = {}
    n = max(80, width * height // 14000)
    for _ in range(n):
        x = rng.randrange(width)
        y = rng.randrange(height)
        length = rng.randint(height // 40 + 6, height // 14 + 10)
        bright = rng.randint(150, 240)
        for k in range(length):
            yy = y + k
            if yy >= height:
                break
            xx = x + k // 3
            if xx < width:
                points.setdefault(yy, []).append((xx, bright - k * 2))
    for y in range(height):
        t = y / max(height - 1, 1)
        base = tuple(_clamp255(tables[c][int(10 + 14 * t)]) for c in range(3))
        row = bytearray(bytes(base) * width)
        for x, bright in points.get(y, ()):
            v = _clamp255(bright)
            row[x * 3:x * 3 + 3] = bytes((v, v, _clamp255(v * 1.06)))
            if x + 1 < width:
                row[(x + 1) * 3:(x + 1) * 3 + 3] = bytes((v // 2,) * 3)
        yield bytes(row)


def _flare_rows(width, height, rng, palette_index):
    tables = _palette_tables(palette_index)
    cx = width * rng.uniform(0.3, 0.7)
    cy = height * rng.uniform(0.35, 0.65)
    narrow = _gauss_profile(width, cx, width * 0.05)
    wide = _gauss_profile(width, cx, width * 0.42, peak=150)
    profile = bytes(_clamp255(narrow[x] + wide[x]) for x in range(width))
    color = tuple(t[235] for t in tables)
    channel_profiles = [profile.translate(_scale_table(c / 255.0)) for c in color]
    sy = height * rng.uniform(0.015, 0.04)
    core_sy = height * 0.16
    for y in range(height):
        fy = math.exp(-((y - cy) ** 2) / (2 * sy * sy)) \
            + 0.35 * math.exp(-((y - cy) ** 2) / (2 * core_sy * core_sy))
        table = _scale_table(min(fy, 1.0))
        yield _interleave([p.translate(table) for p in channel_profiles])


def _weave_rows(width, height, rng):
    cell = 8
    tile = []
    for dy in range(cell):
        row = bytes(
            168 if ((dx // 4) + (dy // 4)) % 2 == 0 else 108
            for dx in range(cell)
        )
        tile.append(row * ((width + cell - 1) // cell))
    for y in range(height):
        factor = 0.94 + 0.12 * ((y * 2654435761 >> 8) % 100) / 100.0
        row = bytearray(tile[y % cell][:width].translate(_scale_table(factor)))
        for _ in range(max(2, width // 640)):   # difetti di trama
            x = rng.randrange(max(1, width - 40))
            length = min(rng.randint(12, 40), width - x)
            row[x:x + length] = bytes([rng.randint(70, 110)]) * length
        yield bytes(row)


def _grid_rows(width, height, rng, palette_index):
    tables = _palette_tables(palette_index)
    major = max(32, width // 60)
    minor = max(8, major // 4)
    base_row = bytearray(bytes([26]) * width)
    for x in range(width):
        if x % major == 0:
            base_row[x] = 110
        elif x % minor == 0:
            base_row[x] = 52
    base_row = bytes(base_row)
    for y in range(height):
        if y % major == 0:
            gray = _scale_table(1.0, 84)
            row = base_row.translate(gray)
        elif y % minor == 0:
            row = base_row.translate(_scale_table(1.0, 26))
        else:
            row = base_row
        yield _interleave([row.translate(t) for t in tables])


def _speckle_rows(gray_rows, width, rng, per_row, dark=True):
    for row in gray_rows:
        buf = bytearray(row)
        for _ in range(per_row):
            x = rng.randrange(width)
            buf[x] = rng.randint(40, 110) if dark else rng.randint(170, 245)
        yield bytes(buf)


# nome, canali, byte/pixel a 1920px di larghezza (misurati), blend,
# tinta possibile, palette default, filtro PNG, esponente scala bpp
TEXTURE_KINDS = [
    ("grana-film-fine",    1, 0.755, "overlay",  True,  0, "none", 0),
    ("grana-film-grossa",  1, 0.902, "overlay",  True,  0, "none", 0),
    ("light-leak-caldo",   3, 0.036, "screen",  False, 1, "up", 1.35),
    ("light-leak-freddo",  3, 0.034, "screen",  False, 2, "up", 1.35),
    ("vignette",           4, 0.008, "normal-alpha", False, 0, "up", 0.8),
    ("carta",              1, 0.281, "multiply", True,  5, "up", 0),
    ("metallo-spazzolato", 1, 0.302, "normal",   True,  2, "sub", 0),
    ("cielo-alba",         3, 0.032, "normal",  False, 3, "up", 1.35),
    ("cielo-giorno",       3, 0.026, "normal",  False, 2, "up", 1.35),
    ("cielo-tramonto",     3, 0.03, "normal",  False, 3, "up", 1.35),
    ("bokeh-caldo",        3, 0.016, "screen",   False, 1, "up", 0.9),
    ("vhs-scanline",       3, 1.242, "overlay",  False, 2, "none", 0),
    ("polvere-graffi",     1, 0.08, "screen",  False, 0, "none", 0),
    ("gradient-mesh-bn",   3, 0.305, "normal",  False, 0, "up", 0),
    ("retino-halftone",    1, 0.008, "multiply", False, 0, "up", 0.8),
    ("nuvole",             1, 0.261, "normal",   True,  2, "up", 0),
    ("fumo",               1, 0.173, "screen",   True,  0, "up", 0),
    ("cemento",            1, 0.61, "normal",   True,  0, "up", 0),
    ("marmo-bn",           1, 0.303, "normal",   True,  0, "up", 0),
    ("legno-bn",           1, 0.394, "normal",   True,  5, "up", 0),
    ("caustics",           1, 0.59, "screen",   True,  2, "up", 0),
    ("stelle",             3, 0.012, "screen",   False, 4, "up", 1.1),
    ("pioggia",            3, 0.042, "screen",  False, 2, "none", 0.45),
    ("flare-anamorfico",   3, 0.027, "screen",  False, 2, "up", 1.15),
    ("tessuto",            1, 0.037, "normal",   True,  5, "up", 0.6),
    ("griglia-tecnica",    3, 0.008, "normal",  False, 2, "up", 0.25),
    ("neve",               3, 0.02, "screen",   False, 0, "up", 0.95),
    ("gradienti-colore",   3, 0.436, "normal",  False, 3, "up", 0),
]
TEXTURE_KIND_MAP = {k[0]: k for k in TEXTURE_KINDS}
SKY_SCHEME_BY_KIND = {"cielo-alba": 0, "cielo-giorno": 1, "cielo-tramonto": 2}


def _texture_rows(spec: AssetSpec, width: int, height: int):
    kind = spec.params["texture_kind"]
    variant = spec.params.get("variante", 0)
    palette = spec.params.get("palette", 0)
    tint = spec.params.get("tint", False)
    rng = random.Random(spec.seed)

    def maybe_tint(rows):
        return _tint_rows(rows, palette) if tint else rows

    if kind == "grana-film-fine":
        sigma = 12.0 + (variant % 4) * 2.5
        return maybe_tint(_noise_rows(width, height, rng, 128, sigma))
    if kind == "grana-film-grossa":
        sigma = 30.0 + (variant % 3) * 6.0
        return maybe_tint(_noise_rows(width, height, rng, 128, sigma))
    if kind in ("light-leak-caldo", "light-leak-freddo"):
        return _light_leak_rows(width, height, rng, palette)
    if kind == "vignette":
        return _vignette_rows(width, height, rng)
    if kind == "carta":
        rows = _value_noise_rows(
            width, height, rng,
            [(64, 24), (32, 32), (16, 32), (8, 24), (4, 16)],
            _contrast_table(228, 0.5))
        return maybe_tint(rows)
    if kind == "metallo-spazzolato":
        return maybe_tint(_metal_rows(width, height, rng, vertical=bool(variant % 2)))
    if kind in SKY_SCHEME_BY_KIND:
        scheme = (SKY_SCHEME_BY_KIND[kind] + variant) % len(SKY_SCHEMES)
        return _sky_rows(width, height, rng, scheme)
    if kind == "bokeh-caldo":
        return _bokeh_rows(width, height, rng, palette)
    if kind == "neve":
        return _bokeh_rows(width, height, rng, palette, gray=True,
                           count=max(60, width * height // 90000),
                           bg=(18, 20, 26), radius_range=(0.008, 0.05))
    if kind == "vhs-scanline":
        return _vhs_rows(width, height, rng)
    if kind == "polvere-graffi":
        return _dust_rows(width, height, rng)
    if kind == "gradient-mesh-bn":
        gray = _value_noise_rows(width, height, rng,
                                 [(128, 72), (64, 56)], _contrast_table(128, 1.45))
        return _tint_rows(gray, palette)
    if kind == "gradienti-colore":
        gray = _value_noise_rows(width, height, rng,
                                 [(128, 56), (64, 44), (32, 28)],
                                 _contrast_table(128, 1.25))
        return _tint_rows(gray, palette)
    if kind == "retino-halftone":
        return _halftone_rows(width, height, rng)
    if kind == "nuvole":
        table = _table_from_func(
            ("nuvole", variant % 3),
            lambda i: 56 + i * 0.2 if i < 110 else 78 + (i - 110) * 2.6)
        rows = _value_noise_rows(width, height, rng,
                                 [(128, 40), (64, 40), (32, 32), (16, 16)], table)
        return maybe_tint(rows)
    if kind == "fumo":
        table = _table_from_func(
            ("fumo", variant % 3),
            lambda i: 0 if i < 124 else (i - 124) * 3.2)
        rows = _value_noise_rows(width, height, rng,
                                 [(128, 40), (64, 40), (32, 32), (16, 16)], table)
        return maybe_tint(rows)
    if kind == "cemento":
        rows = _value_noise_rows(
            width, height, rng,
            [(64, 20), (32, 28), (16, 32), (8, 28), (4, 20)],
            _contrast_table(140, 1.25))
        rows = _speckle_rows(rows, width, rng, max(4, width // 14))
        return maybe_tint(rows)
    if kind == "marmo-bn":
        table = _table_from_func(
            ("marmo", variant % 4),
            lambda i: 240 - 190 * math.exp(-(((i - 128) / 6.0) ** 2))
            - 50 * math.exp(-(((i - 84) / 12.0) ** 2)))
        rows = _value_noise_rows(width, height, rng,
                                 [(128, 48), (64, 40), (32, 24), (16, 16)], table)
        return maybe_tint(rows)
    if kind == "legno-bn":
        table = _table_from_func(
            ("legno", variant % 4),
            lambda i: 148 + 72 * math.sin(i * 0.105 + variant))
        rows = _value_noise_rows(width, height, rng,
                                 [(64, 56), (32, 44), (16, 28)], table)
        return maybe_tint(rows)
    if kind == "caustics":
        table = _table_from_func(
            ("caustics", variant % 4),
            lambda i: 255 * max(math.exp(-(((i - 112) / 4.5) ** 2)),
                                math.exp(-(((i - 146) / 5.0) ** 2))))
        rows = _value_noise_rows(width, height, rng,
                                 [(32, 40), (16, 48), (8, 40)], table)
        return maybe_tint(rows)
    if kind == "stelle":
        return _stars_rows(width, height, rng, palette)
    if kind == "pioggia":
        return _rain_rows(width, height, rng, palette)
    if kind == "flare-anamorfico":
        return _flare_rows(width, height, rng, palette)
    if kind == "tessuto":
        return maybe_tint(_weave_rows(width, height, rng))
    if kind == "griglia-tecnica":
        return _grid_rows(width, height, rng, palette)
    raise ValueError(f"texture sconosciuta: {kind}")


def _texture_spec(kind_name, index, variant, seed, width, height):
    (_name, channels, bpp, blend, tintable, default_palette,
     png_filter, scale_exp) = TEXTURE_KIND_MAP[kind_name]
    # una variante su tre delle texture grigie diventa tinta RGB (palette
    # diversa): asset davvero diverso, non un duplicato.
    tint = bool(tintable and variant % 3 == 2)
    if tint:
        channels = 3
        bpp *= 1.75
    palette = (default_palette + variant) % len(PALETTES)
    factor = min(8.0, max(0.35, (1920.0 / width) ** scale_exp)) if scale_exp else 1.0
    est = int(width * height * bpp * factor + 1024 + (width + height) // 2)
    name = kind_name if variant == 0 else f"{kind_name}-v{variant + 1:02d}"
    asset_seed = seed + 100003 * (index + 1) + 7919 * variant
    tags = ["texture", f"blend:{blend}", f"{width}x{height}",
            f"seed:{asset_seed}"]
    if variant:
        tags.append(f"variante:{variant + 1}")
    if tint:
        tags.append(f"tinta:{PALETTES[palette][0]}")
    return AssetSpec(
        path=f"textures/{name}.png", category="texture", tags=tags,
        kind="texture", name=name, est_bytes=est, seed=asset_seed,
        params={"texture_kind": kind_name, "variante": variant,
                "palette": palette, "tint": tint, "channels": channels,
                "png_filter": png_filter},
    )


def _texture_round_specs(variant, seed, width, height):
    return [
        _texture_spec(kind[0], i, variant, seed, width, height)
        for i, kind in enumerate(TEXTURE_KINDS)
    ]


# --------------------------------------------------------------------------
# Progetto di esempio: 4 scene PNG 1920x1080 B/N procedurali
# --------------------------------------------------------------------------

SCENE_W, SCENE_H = 1920, 1080
SCENES = [
    ("01-citta-skyline", "Citta' skyline"),
    ("02-interno", "Interno"),
    ("03-ritratto-astratto", "Ritratto astratto geometrico"),
    ("04-paesaggio", "Paesaggio"),
]


def _fill(row: bytearray, x0: int, x1: int, value: int):
    x0, x1 = max(0, x0), min(len(row), x1)
    if x1 > x0:
        row[x0:x1] = bytes([value]) * (x1 - x0)


def _circle_span(row, cx, cy, radius, y, value):
    dy = y - cy
    if abs(dy) <= radius:
        half = int(math.sqrt(radius * radius - dy * dy))
        _fill(row, cx - half, cx + half, value)


def _trapezoid_span(row, cx, top, bottom, half_top, half_bottom, y, value):
    if top <= y <= bottom:
        t = 0.0 if bottom == top else (y - top) / (bottom - top)
        half = int(half_top + (half_bottom - half_top) * t)
        _fill(row, cx - half, cx + half, value)


def _scene_rows(scene: str, seed: int):
    rng = random.Random(seed)
    W, H = SCENE_W, SCENE_H
    if scene == "01-citta-skyline":
        buildings = []
        windows = {}
        x = -40
        while x < W:
            bw = rng.randint(100, 230)
            bh = rng.randint(280, 640)
            gray = rng.randint(26, 72)
            buildings.append((x, bw, bh, gray))
            for wy in range(H - bh + 30, 750, 34):
                for wx in range(x + 16, x + bw - 16, 30):
                    if rng.random() < 0.42:
                        windows.setdefault(wy, []).append(wx)
            x += bw + rng.randint(6, 30)
        for y in range(H):
            if y < 760:
                sky = int(212 - 92 * (y / 760))
                row = bytearray(bytes([sky]) * W)
                _circle_span(row, 1580, 175, 72, y, 238)
            else:
                row = bytearray(bytes([42]) * W)
            for bx, bw, bh, gray in buildings:
                if y >= H - bh and y < 790:
                    _fill(row, bx, bx + bw, gray)
            for wx in windows.get(y, ()):
                _fill(row, wx, wx + 9, 232)
            if y >= 800 and y % 26 == 0:   # riflessi sull'acqua/strada
                for _ in range(26):
                    rx = rng.randrange(W - 70)
                    _fill(row, rx, rx + rng.randint(18, 64), rng.randint(90, 160))
            yield bytes(row)
    elif scene == "02-interno":
        for y in range(H):
            if y < 760:
                wall = int(196 - 44 * (y / 760))
                row = bytearray(bytes([wall]) * W)
            else:
                floor = int(112 - 42 * ((y - 760) / 320))
                row = bytearray(bytes([floor]) * W)
                for xb in range(-600, W + 600, 240):   # assi in prospettiva
                    px = int(960 + (xb - 960) * (1 + (y - 760) / 320 * 0.85))
                    _fill(row, px, px + 4, 58)
            # finestra con skyline fuori
            if 140 <= y <= 620:
                _fill(row, 240, 770, 228)
                _trapezoid_span(row, 420, 430, 620, 0, 150, y, 120)
                _trapezoid_span(row, 640, 480, 620, 0, 120, y, 96)
                _fill(row, 240, 256, 34); _fill(row, 754, 770, 34)
                _fill(row, 497, 513, 34)
                if y < 156 or y > 604 or 372 <= y <= 388:
                    _fill(row, 240, 770, 34)
            # quadro sulla parete
            if 190 <= y <= 470:
                _fill(row, 1080, 1420, 240)
                _circle_span(row, 1250, 330, 92, y, 70)
                if y < 206 or y > 454:
                    _fill(row, 1080, 1420, 30)
                _fill(row, 1080, 1096, 30); _fill(row, 1404, 1420, 30)
            # lampada
            _circle_span(row, 1680, 380, 190, y, 214)
            _trapezoid_span(row, 1680, 300, 440, 58, 112, y, 244)
            if 440 <= y <= 800:
                _fill(row, 1674, 1686, 36)
            # tavolo
            if 720 <= y <= 752:
                _fill(row, 1040, 1660, 40)
            if 752 < y <= 960:
                _fill(row, 1080, 1104, 40); _fill(row, 1596, 1620, 40)
            # divano
            if 790 <= y <= 990:
                _fill(row, 170, 920, 64)
                if y < 822:
                    _fill(row, 170, 920, 78)
                for seam in (420, 670):
                    _fill(row, seam, seam + 6, 44)
            yield bytes(row)
    elif scene == "03-ritratto-astratto":
        for y in range(H):
            base = int(226 - 60 * (y / H))
            row = bytearray(bytes([base]) * W)
            for x0 in range(1150, W, 96):      # strisce diagonali a destra
                if ((x0 + y) // 96) % 2 == 0:
                    _fill(row, x0, x0 + 48, 196)
            _trapezoid_span(row, 430, 120, 560, 0, 300, y, 176)   # triangolo
            _circle_span(row, 960, 385, 282, y, 34)               # capelli
            _circle_span(row, 960, 445, 258, y, 206)              # volto
            if 650 <= y <= 790:
                _fill(row, 898, 1022, 186)                        # collo
            _trapezoid_span(row, 960, 770, H, 190, 540, y, 54)    # spalle
            if 428 <= y <= 444:                                   # occhi
                _fill(row, 848, 914, 28); _fill(row, 1006, 1072, 28)
            if 398 <= y <= 410:                                   # sopracciglia
                _fill(row, 842, 920, 40); _fill(row, 1000, 1078, 40)
            if 478 <= y <= 566:                                   # naso
                _fill(row, 954, 966, 150)
            if 592 <= y <= 604:                                   # bocca
                _fill(row, 898, 1022, 88)
            _circle_span(row, 702, 560, 20, y, 244)               # orecchini
            _circle_span(row, 1218, 560, 20, y, 244)
            yield bytes(row)
    elif scene == "04-paesaggio":
        clouds = [(420, 210, 300, 54), (1250, 150, 380, 64), (1620, 300, 260, 46)]
        trees = [(240, 838), (420, 862), (1500, 850), (1700, 826), (1080, 872)]
        for y in range(H):
            if y < 820:
                sky = int(228 - 78 * (y / 820))
                row = bytearray(bytes([sky]) * W)
            else:
                lake = int(164 - 54 * ((y - 820) / 260))
                row = bytearray(bytes([lake]) * W)
            _circle_span(row, 430, 250, 92, y, 246)               # sole/luna
            for cx, cy, rx, ry in clouds:                         # nuvole ellittiche
                dy = (y - cy) / ry
                if abs(dy) <= 1:
                    half = int(rx * math.sqrt(1 - dy * dy))
                    _fill(row, cx - half, cx + half, 238)
            _trapezoid_span(row, 480, 360, 830, 0, 760, y, 122)   # montagne
            _trapezoid_span(row, 1380, 300, 830, 0, 820, y, 96)
            _trapezoid_span(row, 900, 560, 850, 0, 980, y, 58)    # collina
            for tx, base_y in trees:
                _trapezoid_span(row, tx, base_y - 150, base_y, 0, 52, y, 32)
                if base_y <= y <= base_y + 36:
                    _fill(row, tx - 6, tx + 6, 32)
            if y >= 850 and y % 22 == 0:                          # increspature
                for _ in range(30):
                    rx = rng.randrange(W - 90)
                    _fill(row, rx, rx + rng.randint(24, 84), rng.randint(196, 238))
            yield bytes(row)
    else:
        raise ValueError(f"scena sconosciuta: {scene}")


SAMPLE_README = """\
Progetto di esempio VTool
=========================

Contenuto
---------
- progetto-esempio.vtoolproj : progetto con 4 scene B/N procedurali
  (citta' skyline, interno, ritratto astratto geometrico, paesaggio),
  titolo di esempio, marker per scena e traccia audio vuota da riempire.
- media/ : le 4 immagini PNG 1920x1080 usate dalle clip del progetto.

Come aprirlo
------------
1. Apri VTool e scegli "Apri progetto".
2. Seleziona progetto-esempio.vtoolproj in questa cartella.
3. Le clip puntano ai file in media/: se VTool chiede di ricollegare i
   media, indica la cartella media/ qui accanto.
4. Premi play: ogni scena dura 4 secondi (16 secondi totali, 25 fps).
5. Sostituisci titolo, effetti e musica con i tuoi: e' un template di
   partenza, non un progetto finito. Se la tua versione di VTool importa
   i progetti in modo diverso, crea un progetto 1920x1080 a 25 fps e
   importa le PNG di media/ in ordine: i marker nel file .vtoolproj
   indicano i tempi di taglio.

Licenza: MIT, asset originali generati da script (vedi LICENSE-ASSETS.txt
nella radice del pack). Le scene sono illustrazioni procedurali in bianco
e nero, non fotografie.
"""


def _sample_specs(seed: int):
    specs = []
    media = [f"media/{slug}.png" for slug, _ in SCENES]
    obj = _project_obj("Progetto di esempio", "sample", "Progetto di esempio VTool",
                       "Quattro scene procedurali B/N", "glow", 16, media=media)
    data = _json_bytes(obj)
    specs.append(AssetSpec(
        path="sample-project/progetto-esempio.vtoolproj",
        category="sample-project",
        tags=["sample", "template-di-partenza", "vtoolproj"],
        kind="template", name="progetto-esempio", est_bytes=len(data),
        seed=seed + 400, content=data,
    ))
    readme = SAMPLE_README.encode("utf-8")
    specs.append(AssetSpec(
        path="sample-project/README.txt", category="sample-project",
        tags=["sample", "istruzioni"], kind="text", name="README",
        est_bytes=len(readme), seed=seed + 401, content=readme,
    ))
    for i, (slug, title) in enumerate(SCENES):
        specs.append(AssetSpec(
            path=f"sample-project/media/{slug}.png", category="sample-project",
            tags=["sample", "scena-bn", f"{SCENE_W}x{SCENE_H}"],
            kind="sample-scene", name=slug, est_bytes=32_000,
            seed=seed + 410 + i, params={"scene": slug, "title": title},
        ))
    return specs


# --------------------------------------------------------------------------
# Piano asset entro il budget
# --------------------------------------------------------------------------

def _plan(target_mb, seed, width, height):
    """Ritorna (spec selezionate in ordine di priorita', nomi esclusi base)."""
    budget = int(target_mb * MIB)
    if budget <= 0:
        raise ValueError("target-mb deve essere positivo")

    luts = _lut_specs(seed)
    presets = _effect_preset_specs(seed)
    titles = _title_preset_specs(seed)
    templates = _template_specs(seed)
    sample = _sample_specs(seed)
    license_data = LICENSE_TEXT.encode("utf-8")
    license_spec = AssetSpec(
        path=LICENSE_NAME, category="licenza", tags=["licenza", "mit"],
        kind="text", name="LICENSE-ASSETS", est_bytes=len(license_data),
        seed=seed, content=license_data,
    )
    base_textures = _texture_round_specs(0, seed, width, height)

    selected: list[AssetSpec] = []
    selected_est = 0

    def try_add(spec, reserve=0):
        nonlocal selected_est
        need = spec.est_bytes + _catalog_reserve(len(selected) + 1)
        if selected_est + need + reserve <= budget:
            selected.append(spec)
            selected_est += spec.est_bytes
            return True
        return False

    # 1) asset leggeri sempre inclusi (preset, titoli, template, licenza)
    for spec in presets + titles + templates + [license_spec]:
        try_add(spec)

    # 2) progetto di esempio, riservando spazio per 1 LUT e 1 texture
    smallest_texture = min(s.est_bytes for s in base_textures)
    core_reserve = min(s.est_bytes for s in luts) + smallest_texture
    for spec in sample:
        try_add(spec, reserve=core_reserve)

    # 3) LUT in ordine, riservando almeno le texture base (o una quota
    #    ragionevole se il budget e' piccolo, cosi' ogni categoria c'e')
    base_texture_total = sum(s.est_bytes for s in base_textures)
    texture_reserve = min(base_texture_total,
                          max(3 * smallest_texture, int(budget * 0.22)))
    # bn-puro per prima: e' la LUT core B/N, garantita anche a target piccoli
    ordered_luts = sorted(luts, key=lambda s: 0 if s.name == "bn-puro" else 1)
    for spec in ordered_luts:
        try_add(spec, reserve=texture_reserve)

    # 4) texture base in ordine di priorita', saltando quelle che non stanno
    for spec in base_textures:
        try_add(spec)

    # 5) varianti texture (seed/parametri diversi) finche' il budget regge
    variant = 1
    while variant <= 200:
        added = 0
        for spec in _texture_round_specs(variant, seed, width, height):
            if try_add(spec):
                added += 1
        if added == 0:
            break
        variant += 1

    # 6) eventuali LUT variante per riempire un residuo senza texture adatte
    index = 0
    while index < 64 and try_add(_lut_variant_spec(index, seed)):
        index += 1

    chosen = {s.path for s in selected}
    excluded = [s.path for s in luts + presets + titles + templates + sample
                + base_textures if s.path not in chosen]
    return selected, excluded


def plan_assets(target_mb=300, seed=651, texture_size=(3840, 2160)):
    """Piano asset (solo stime, nessuna scrittura): lista di dict."""
    width, height = parse_texture_size(texture_size)
    selected, _excluded = _plan(target_mb, seed, width, height)
    return [
        {
            "path": s.path,
            "category": s.category,
            "tags": list(s.tags),
            "kind": s.kind,
            "name": s.name,
            "estimated_bytes": s.est_bytes,
        }
        for s in selected
    ]


# --------------------------------------------------------------------------
# Generazione reale con misura dei byte scritti
# --------------------------------------------------------------------------

def _write_spec(spec: AssetSpec, out_dir: Path, remaining: int, width, height):
    """Scrive un asset su file temporaneo; se supera `remaining` lo scarta.

    Ritorna (size_bytes, sha256) oppure None se non sta nel budget residuo.
    """
    dest = out_dir / spec.path
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    try:
        if spec.content is not None:
            data = spec.content
            if len(data) > remaining:
                return None
            tmp.write_bytes(data)
            size, sha = len(data), hashlib.sha256(data).hexdigest()
        elif spec.kind == "lut":
            data = _lut_bytes(spec.params["lut"], spec.params)
            if len(data) > remaining:
                return None
            tmp.write_bytes(data)
            size, sha = len(data), hashlib.sha256(data).hexdigest()
        elif spec.kind == "texture":
            size, sha = _write_png(tmp, width, height,
                                   spec.params["channels"],
                                   _texture_rows(spec, width, height),
                                   spec.params.get("png_filter", "none"))
            if size > remaining:
                tmp.unlink(missing_ok=True)
                return None
        elif spec.kind == "sample-scene":
            size, sha = _write_png(tmp, SCENE_W, SCENE_H, 1,
                                   _scene_rows(spec.params["scene"], spec.seed),
                                   "up")
            if size > remaining:
                tmp.unlink(missing_ok=True)
                return None
        else:  # pragma: no cover - difensivo
            raise ValueError(f"kind sconosciuto: {spec.kind}")
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, dest)
    return size, sha


def generate(out_dir, target_mb=300, seed=651, texture_size=(3840, 2160)):
    """Genera il pack in out_dir entro target_mb (MiB). Ritorna il catalogo."""
    width, height = parse_texture_size(texture_size)
    budget = int(target_mb * MIB)
    if budget <= 0:
        raise ValueError("target-mb deve essere positivo")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    selected, excluded = _plan(target_mb, seed, width, height)
    included = []          # (spec, size, sha)
    total = 0              # byte reali degli asset (catalogo escluso)

    def remaining():
        return budget - total - _catalog_reserve(len(included) + 1, len(excluded))

    def attempt(spec):
        nonlocal total
        room = remaining()
        if room <= 0:
            return False
        # se la stima e' molto oltre il residuo non vale generare per scartare
        if spec.est_bytes > room * 1.5 and spec.kind in ("texture", "sample-scene"):
            return False
        result = _write_spec(spec, out, room, width, height)
        if result is None:
            return False
        size, sha = result
        included.append((spec, size, sha))
        total += size
        return True

    for spec in selected:
        if not attempt(spec):
            excluded.append(spec.path)

    # Riempimento dinamico: se le stime erano prudenti resta margine reale;
    # aggiungi varianti ulteriori (o LUT variante) finche' qualcosa ci sta.
    max_variant = max([s.params.get("variante", 0) for s, _, _ in included
                       if s.kind == "texture"] + [0])
    used_paths = {s.path for s, _, _ in included}
    filler = []
    next_variant = max_variant + 1
    lut_index = 0
    rounds_added = 0
    while rounds_added <= 40:
        if not filler:
            filler = [s for s in _texture_round_specs(next_variant, seed, width, height)
                      if s.path not in used_paths]
            filler += [_lut_variant_spec(lut_index + i, seed) for i in range(8)]
            lut_index += 8
            next_variant += 1
            rounds_added += 1
        progressed = False
        for spec in list(filler):
            if spec.est_bytes <= remaining():
                filler.remove(spec)
                if attempt(spec):
                    used_paths.add(spec.path)
                    progressed = True
                else:
                    excluded.append(spec.path)
        if not progressed:
            # nessuna variante del pool ci sta: se il residuo e' sotto la
            # piu' piccola stima possibile, abbiamo finito davvero
            smallest = min((s.est_bytes for s in filler), default=0)
            if remaining() < smallest or rounds_added > 40:
                break
            filler = []

    # Catalogo: total_bytes include il catalogo stesso (iterazione sul
    # numero di cifre finche' la dimensione si stabilizza).
    def build_catalog(total_bytes):
        return {
            "version": 1,
            "generated_by": "scripts/generate_asset_pack.py (VTool)",
            "license": LICENSE_LINE,
            "seed": seed,
            "target_mb": target_mb,
            "texture_size": f"{width}x{height}",
            "total_bytes": total_bytes,
            "assets": [
                {
                    "path": spec.path,
                    "category": spec.category,
                    "tags": list(spec.tags),
                    "size_bytes": size,
                    "sha256": sha,
                }
                for spec, size, sha in included
            ],
            "excluded": sorted(set(excluded))[:200],
        }

    while True:
        catalog = build_catalog(0)
        data = _json_bytes(catalog)
        for _ in range(6):
            catalog = build_catalog(total + len(data))
            new_data = _json_bytes(catalog)
            if len(new_data) == len(data):
                data = new_data
                break
            data = new_data
        if total + len(data) <= budget or not included:
            break
        # salvaguardia: catalogo piu' grande della riserva -> rimuovi
        # l'ultimo asset non essenziale e ricostruisci
        spec, size, _sha = included.pop()
        (out / spec.path).unlink(missing_ok=True)
        total -= size
        excluded.append(spec.path)

    (out / CATALOG_NAME).write_bytes(data)
    catalog["total_bytes"] = total + len(data)
    return catalog


# --------------------------------------------------------------------------
# Report e CLI
# --------------------------------------------------------------------------

def _print_table(rows, total_bytes, target_mb, excluded_count=0, estimated=False):
    """rows: [(categoria, conteggio, byte), ...]"""
    label = "stima" if estimated else "reale"
    print(f"{'categoria':<20} {'asset':>6} {'MB':>10}")
    print("-" * 38)
    for category, count, size in rows:
        print(f"{category:<20} {count:>6} {size / MIB:>10.2f}")
    print("-" * 38)
    budget = int(target_mb * MIB)
    print(f"{'TOTALE (' + label + ')':<20} {sum(c for _, c, _ in rows):>6} "
          f"{total_bytes / MIB:>10.2f}")
    print(f"Target: {target_mb} MB | margine: {(budget - total_bytes) / MIB:.2f} MB"
          f" | esclusi: {excluded_count}")


def _category_rows(items):
    """items: [(categoria, byte), ...] -> righe ordinate per categoria."""
    agg = {}
    for category, size in items:
        count, total = agg.get(category, (0, 0))
        agg[category] = (count + 1, total + size)
    rows = []
    for category in CATEGORY_ORDER:
        if category in agg:
            count, total = agg.pop(category)
            rows.append((category, count, total))
    for category in sorted(agg):
        count, total = agg[category]
        rows.append((category, count, total))
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Genera l'asset pack procedurale VTool (MIT, deterministico).")
    parser.add_argument("--out-dir", default="dist-assets",
                        help="cartella di destinazione (default: dist-assets)")
    parser.add_argument("--target-mb", type=float, default=300,
                        help="budget totale del pack in MiB (default: 300)")
    parser.add_argument("--seed", type=int, default=651,
                        help="seed deterministico (default: 651)")
    parser.add_argument("--texture-size", default="3840x2160",
                        help="risoluzione texture WxH (default: 3840x2160)")
    parser.add_argument("--dry-run", action="store_true",
                        help="stampa piano e stima senza scrivere nulla")
    args = parser.parse_args(argv)

    width, height = parse_texture_size(args.texture_size)
    target = int(args.target_mb) if float(args.target_mb).is_integer() else args.target_mb

    if args.dry_run:
        selected, excluded = _plan(target, args.seed, width, height)
        print(f"DRY-RUN asset pack VTool: target {target} MB, seed {args.seed}, "
              f"texture {width}x{height} (nessuna scrittura)")
        for spec in selected:
            print(f"  {spec.path:<48} {spec.category:<18} "
                  f"{spec.est_bytes / MIB:8.3f} MB (stima)")
        reserve = _catalog_reserve(len(selected), len(excluded))
        items = [(s.category, s.est_bytes) for s in selected]
        items.append(("catalogo", reserve))
        total_est = sum(s.est_bytes for s in selected) + reserve
        _print_table(_category_rows(items), total_est, target,
                     excluded_count=len(excluded), estimated=True)
        if excluded:
            print("Esclusi dal piano (budget): " + ", ".join(excluded[:20])
                  + (" ..." if len(excluded) > 20 else ""))
        return 0

    catalog = generate(args.out_dir, target_mb=target, seed=args.seed,
                       texture_size=(width, height))
    items = [(a["category"], a["size_bytes"]) for a in catalog["assets"]]
    catalog_bytes = catalog["total_bytes"] - sum(a["size_bytes"] for a in catalog["assets"])
    items.append(("catalogo", catalog_bytes))
    print(f"Asset pack generato in {args.out_dir} "
          f"(seed {args.seed}, texture {width}x{height})")
    _print_table(_category_rows(items), catalog["total_bytes"], target,
                 excluded_count=len(catalog["excluded"]))
    if catalog["excluded"]:
        print("Esclusi (budget): " + ", ".join(catalog["excluded"][:20])
              + (" ..." if len(catalog["excluded"]) > 20 else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
