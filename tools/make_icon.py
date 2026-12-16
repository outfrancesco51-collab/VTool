#!/usr/bin/env python3
"""Export the hand-drawn VTool icon (assets/icon.svg) to PNG + ICO.

No image generation: the same wrench-V geometry is redrawn with Pillow
at 4x and downscaled, with a deterministic hand jitter on the outlines.
Usage: python tools/make_icon.py [out_dir]   (default: assets/)
"""
from __future__ import annotations
import random, sys
from pathlib import Path
from PIL import Image, ImageDraw

S = 2048  # supersample canvas, downscaled to 512

def _jitter(pts, rng, amt=7):
    return [(x + rng.uniform(-amt, amt), y + rng.uniform(-amt, amt)) for x, y in pts]

def draw(size: int = 512) -> Image.Image:
    rng = random.Random(7)
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    k = S / 512
    d.rounded_rectangle([18*k, 21*k, 492*k, 491*k], radius=96*k, fill=(10, 10, 10, 255))
    left = [(151,82),(196,126),(170,151),(205,187),(262,401),(219,414),(139,202),(108,171),(137,142),(103,108)]
    right = [(364,79),(318,125),(345,149),(309,188),(254,402),(298,413),(376,200),(407,168),(377,140),(411,105)]
    for pts, fill in ((left, (250,250,250,255)), (right, (232,232,232,255))):
        p = [(x*k, y*k) for x, y in _jitter(pts, rng)]
        d.polygon(p, fill=fill)
        d.line(p + [p[0]], fill=(10,10,10,255), width=int(7*k), joint="curve")
    for jaw in ([(151,82),(196,126),(170,151)], [(364,79),(318,125),(345,149)]):
        d.line([(x*k, y*k) for x, y in jaw], fill=(10,10,10,255), width=int(13*k), joint="curve")
    d.ellipse([(257-34)*k, (397-34)*k, (257+34)*k, (397+34)*k],
              fill=(10,10,10,255), outline=(250,250,250,255), width=int(9*k))
    bolt = [(241,382),(274,381),(283,398),(272,414),(242,413),(233,397)]
    d.polygon([(x*k, y*k) for x, y in bolt], fill=(250,250,250,255))
    for x, y, r in [(84,300,3),(430,286,3),(256,462,2),(70,120,2),(446,130,2)]:
        d.ellipse([(x-r)*k, (y-r)*k, (x+r)*k, (y+r)*k], fill=(250,250,250,140))
    return img.resize((size, size), Image.LANCZOS)

def main() -> int:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "assets"
    out.mkdir(parents=True, exist_ok=True)
    icon = draw(512)
    icon.save(out / "icon-512.png")
    icon.resize((256, 256), Image.LANCZOS).save(out / "icon-256.png")
    icon.save(out / "icon.ico", sizes=[(16,16),(32,32),(48,48),(64,64),(128,128),(256,256)])
    print(f"icon-512.png, icon-256.png, icon.ico -> {out}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
