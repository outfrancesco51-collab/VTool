#!/usr/bin/env python3
"""Genera logo ufficiale VTool PNG + ICO dalla stessa geometria dell'SVG.

Uso: python scripts/make_logo.py
Produce assets/icon.png (512), assets/icon-256.png, assets/icon.ico
(multi-size 16..256, per installer Windows) e frontend/public/icon.png.
Richiede Pillow. I binari non passano dal push snapshot UTF-8: vanno
generati in CI/installer o caricati via GitHub web — lo script è la fonte.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _lerp(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def render(size: int = 1024):
    from PIL import Image, ImageDraw
    s = size / 512.0
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    # sfondo gradiente diagonale dentro rounded-rect via maschera
    grad = Image.new("RGBA", (size, size))
    px = grad.load()
    stops = [(23, 18, 51), (11, 14, 29), (3, 19, 28)]
    for y in range(size):
        for x in range(0, size, 4):
            t = (x + y) / (2 * size)
            c = _lerp(stops[0], stops[1], t * 2) if t < 0.5 else \
                _lerp(stops[1], stops[2], (t - 0.5) * 2)
            for dx in range(4):
                if x + dx < size:
                    px[x + dx, y] = c + (255,)
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        [0, 0, size - 1, size - 1], radius=int(116 * s), fill=255)
    img.paste(grad, (0, 0), mask)
    d = ImageDraw.Draw(img, "RGBA")
    d.rounded_rectangle([22 * s, 22 * s, 490 * s, 490 * s],
                        radius=int(98 * s), outline=(255, 255, 255, 36),
                        width=max(2, int(3 * s)))
    # orbita tratteggiata
    import math
    for deg in range(0, 360, 7):
        a1, a2 = math.radians(deg), math.radians(deg + 3.5)
        t = deg / 360.0
        c = _lerp((139, 92, 255), (34, 211, 238), t) if t < 0.5 else \
            _lerp((34, 211, 238), (255, 77, 141), (t - 0.5) * 2)
        d.line([(256 + 196 * math.cos(a1)) * s, (256 + 196 * math.sin(a1)) * s,
                (256 + 196 * math.cos(a2)) * s, (256 + 196 * math.sin(a2)) * s],
               fill=c + (90,), width=max(2, int(6 * s)))
    # V prisma con gradiente per strisce verticali
    v_mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(v_mask).polygon(
        [(x * s, y * s) for x, y in
         [(116, 118), (226, 118), (256, 238), (286, 118), (396, 118),
          (256, 404)]], fill=255)
    v_grad = Image.new("RGBA", (size, size))
    vp = v_grad.load()
    for x in range(size):
        t = max(0.0, min(1.0, (x / size - 0.18) / 0.64))
        c = _lerp((139, 92, 255), (34, 211, 238), t * 2) if t < 0.5 else \
            _lerp((34, 211, 238), (255, 77, 141), (t - 0.5) * 2)
        for y in range(0, size, 8):
            for dy in range(8):
                if y + dy < size:
                    vp[x, y + dy] = c + (255,)
    img.paste(v_grad, (0, 0), v_mask)
    d = ImageDraw.Draw(img, "RGBA")
    overlay = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    ImageDraw.Draw(overlay).polygon(
        [(x * s, y * s) for x, y in
         [(116, 118), (226, 118), (256, 238), (256, 404)]],
        fill=(255, 255, 255, 41))
    img.alpha_composite(overlay)
    d = ImageDraw.Draw(img, "RGBA")
    d.polygon([(x * s, y * s) for x, y in [(232, 206), (318, 256), (232, 306)]],
              fill=(240, 252, 255, 255))
    d.ellipse([(396 - 17) * s, (118 - 17) * s, (396 + 17) * s, (118 + 17) * s],
              fill=(34, 211, 238, 255))
    d.ellipse([(396 - 7) * s, (118 - 7) * s, (396 + 7) * s, (118 + 7) * s],
              fill=(6, 32, 43, 255))
    d.ellipse([(116 - 11) * s, (394 - 11) * s, (116 + 11) * s, (394 + 11) * s],
              fill=(255, 77, 141, 255))
    return img


def main() -> None:
    from PIL import Image
    big = render(1024)
    (ROOT / "assets").mkdir(exist_ok=True)
    big.resize((512, 512), Image.LANCZOS).save(ROOT / "assets" / "icon.png")
    big.resize((256, 256), Image.LANCZOS).save(ROOT / "assets" / "icon-256.png")
    sizes = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64),
             (128, 128), (256, 256)]
    big.resize((256, 256), Image.LANCZOS).save(
        ROOT / "assets" / "icon.ico", format="ICO", sizes=sizes)
    public = ROOT / "frontend" / "public"
    public.mkdir(parents=True, exist_ok=True)
    big.resize((512, 512), Image.LANCZOS).save(public / "icon.png")
    print("logo: assets/icon.png assets/icon-256.png assets/icon.ico "
          "frontend/public/icon.png")


if __name__ == "__main__":
    main()
