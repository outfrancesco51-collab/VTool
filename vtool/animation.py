"""Animation studio tools (v6.5): hand-drawn assist, palette RL.

Support for OpenToonz, Clip Studio Paint, Procreate and Photoshop is
interchange-based and honest: palette files (.aco/.ase/.gpl/.swatches),
xsheet CSV, frame lists and project bundles VTool can read/write.
Proprietary project internals (.clip, .procreate) are never faked or
rewritten; VTool exports assets those apps import natively.

Drawing help is NON-generative: stabiliser smoothing of the artist's
own stroke points, perspective guides, onion-skin/timing plans.
The palette assistant learns from yes/no/almost feedback with a
contextual bandit + Q-learning over HSV adjustments (mathematical
scores: DeltaE, saturation/value targets, UCB exploration).
"""
from __future__ import annotations

import colorsys
import io
import json
import math
import random
import struct
import zipfile
from pathlib import Path

APPS = {
    "opentoonz": {"palette": [".gpl", ".aco", ".ase"],
                  "project": "scene folder + xsheet CSV + frame list",
                  "note": "OpenToonz imports GPL palettes; levels are "
                          "image sequences VTool can list/rename-plan."},
    "clip_studio_paint": {"palette": [".aco", ".ase"],
                          "project": "asset bundle (palette + frames)",
                          "note": ".clip is proprietary: VTool exports "
                                  "palettes/frames CSP imports, it does "
                                  "not rewrite .clip files."},
    "procreate": {"palette": [".swatches"],
                  "project": "asset bundle (palette + frames)",
                  "note": ".procreate is proprietary: export .swatches "
                          "palette + PNG frames for import."},
    "photoshop": {"palette": [".aco", ".ase"],
                  "project": "asset bundle (palette + frames)",
                  "note": "Photoshop imports ACO/ASE swatches natively."},
}


def hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))  # type: ignore


def rgb_to_hex(rgb) -> str:
    return "#%02x%02x%02x" % tuple(max(0, min(255, int(c))) for c in rgb)


def rgb_to_hsv(rgb) -> tuple[float, float, float]:
    r, g, b = (c / 255 for c in rgb)
    return colorsys.rgb_to_hsv(r, g, b)


def hsv_to_rgb(h, s, v) -> tuple[int, int, int]:
    r, g, b = colorsys.hsv_to_rgb(h % 1.0, max(0, min(1, s)),
                                  max(0, min(1, v)))
    return (round(r * 255), round(g * 255), round(b * 255))


def _lab(rgb):
    def f(c):
        c /= 255
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = f(rgb[0]), f(rgb[1]), f(rgb[2])
    x = (r * .4124 + g * .3576 + b * .1805) / .95047
    y = r * .2126 + g * .7152 + b * .0722
    z = (r * .0193 + g * .1192 + b * .9505) / 1.08883
    def t(u):
        return u ** (1 / 3) if u > .008856 else 7.787 * u + 16 / 116
    x, y, z = t(x), t(y), t(z)
    return (116 * y - 16, 500 * (x - y), 200 * (y - z))


def delta_e(rgb1, rgb2) -> float:
    """CIE76 Delta E: perceptual colour distance (0 = identical)."""
    a, b = _lab(rgb1), _lab(rgb2)
    return round(math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b))), 3)


# -- palette interchange ------------------------------------------------

def write_gpl(colors, name="VTool Palette") -> bytes:
    lines = ["GIMP Palette", f"Name: {name}", "Columns: 8", "#"]
    for c in colors:
        r, g, b = hex_to_rgb(c["hex"]) if isinstance(c, dict) else c
        label = c.get("name", "") if isinstance(c, dict) else ""
        lines.append(f"{r:3d} {g:3d} {b:3d}\t{label}".rstrip())
    return ("\n".join(lines) + "\n").encode()


def read_gpl(data: bytes) -> list[dict]:
    out = []
    for line in data.decode("utf-8", "ignore").splitlines():
        parts = line.split()
        if len(parts) >= 3 and all(p.isdigit() for p in parts[:3]):
            rgb = tuple(int(p) for p in parts[:3])
            out.append({"hex": rgb_to_hex(rgb),
                        "name": " ".join(parts[3:])})
    return out


def write_aco(colors) -> bytes:
    """Photoshop ACO v1+v2 (RGB, with names in v2)."""
    rgbs = [hex_to_rgb(c["hex"]) if isinstance(c, dict) else c
            for c in colors]
    names = [c.get("name", "") if isinstance(c, dict) else ""
             for c in colors]
    buf = io.BytesIO()
    for version in (1, 2):
        buf.write(struct.pack(">HH", version, len(rgbs)))
        for (r, g, b), name in zip(rgbs, names):
            buf.write(struct.pack(">HHHHH", 0, r * 257, g * 257,
                                  b * 257, 0))
            if version == 2:
                encoded = (name or rgb_to_hex((r, g, b))).encode(
                    "utf-16-be") + b"\x00\x00"
                buf.write(struct.pack(">I", len(encoded) // 2))
                buf.write(encoded)
    return buf.getvalue()


def read_aco(data: bytes) -> list[dict]:
    if len(data) < 4:
        return []
    version, count = struct.unpack(">HH", data[:4])
    off, out = 4, []
    for _ in range(count):
        if off + 10 > len(data):
            break
        space, r, g, b, _ = struct.unpack(">HHHHH", data[off:off + 10])
        off += 10
        name = ""
        if version == 2 and off + 4 <= len(data):
            n = struct.unpack(">I", data[off:off + 4])[0]
            off += 4
            raw = data[off:off + n * 2]
            name = raw.decode("utf-16-be", "ignore").rstrip("\x00")
            off += n * 2
        if space == 0:
            out.append({"hex": rgb_to_hex((r // 257, g // 257, b // 257)),
                        "name": name})
    return out


def write_ase(colors, group="VTool") -> bytes:
    """Adobe Swatch Exchange (.ase), RGB float blocks."""
    blocks = []
    def block(kind, payload):
        return struct.pack(">HI", kind, len(payload)) + payload
    name = (group + "\x00").encode("utf-16-be")
    blocks.append(block(0xC001, struct.pack(">H", len(group) + 1) + name))
    for c in colors:
        rgb = hex_to_rgb(c["hex"]) if isinstance(c, dict) else c
        label = (c.get("name") if isinstance(c, dict) else "") or \
            rgb_to_hex(rgb)
        encoded = (label + "\x00").encode("utf-16-be")
        payload = struct.pack(">H", len(label) + 1) + encoded + b"RGB " + \
            struct.pack(">fffH", rgb[0] / 255, rgb[1] / 255,
                        rgb[2] / 255, 0)
        blocks.append(block(0x0001, payload))
    blocks.append(block(0xC002, b""))
    return b"ASEF" + struct.pack(">HHI", 1, 0, len(blocks)) + b"".join(blocks)


def read_ase(data: bytes) -> list[dict]:
    if data[:4] != b"ASEF" or len(data) < 12:
        return []
    count = struct.unpack(">I", data[8:12])[0]
    off, out = 12, []
    for _ in range(count):
        if off + 6 > len(data):
            break
        kind, length = struct.unpack(">HI", data[off:off + 6])
        payload = data[off + 6:off + 6 + length]
        off += 6 + length
        if kind != 0x0001 or len(payload) < 2:
            continue
        n = struct.unpack(">H", payload[:2])[0]
        label = payload[2:2 + n * 2].decode("utf-16-be",
                                            "ignore").rstrip("\x00")
        rest = payload[2 + n * 2:]
        if rest[:4] == b"RGB " and len(rest) >= 16:
            r, g, b = struct.unpack(">fff", rest[4:16])
            out.append({"hex": rgb_to_hex((r * 255, g * 255, b * 255)),
                        "name": label})
    return out


def write_swatches(colors, name="VTool") -> bytes:
    """Procreate .swatches: zip with Swatches.json (HSB floats)."""
    sw = []
    for c in colors:
        rgb = hex_to_rgb(c["hex"]) if isinstance(c, dict) else c
        h, s, v = rgb_to_hsv(rgb)
        sw.append({"hue": h, "saturation": s, "brightness": v,
                   "alpha": 1.0, "colorSpace": 0})
    doc = [{"name": name, "swatches": sw}]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("Swatches.json", json.dumps(doc))
    return buf.getvalue()


def read_swatches(data: bytes) -> list[dict]:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            doc = json.loads(zf.read("Swatches.json"))
    except Exception:
        return []
    out = []
    for group in doc:
        for s in group.get("swatches", []):
            if s:
                rgb = hsv_to_rgb(s.get("hue", 0), s.get("saturation", 0),
                                 s.get("brightness", 0))
                out.append({"hex": rgb_to_hex(rgb),
                            "name": group.get("name", "")})
    return out


WRITERS = {".gpl": write_gpl, ".aco": write_aco, ".ase": write_ase,
           ".swatches": write_swatches}
READERS = {".gpl": read_gpl, ".aco": read_aco, ".ase": read_ase,
           ".swatches": read_swatches}


def export_palette(colors, dest: str) -> dict:
    ext = Path(dest).suffix.lower()
    if ext not in WRITERS:
        return {"ok": False, "error": f"unsupported palette format {ext}; "
                f"use {sorted(WRITERS)}"}
    Path(dest).write_bytes(WRITERS[ext](colors))
    return {"ok": True, "path": dest, "colors": len(colors),
            "format": ext}


def import_palette(path: str) -> dict:
    ext = Path(path).suffix.lower()
    if ext not in READERS or not Path(path).is_file():
        return {"ok": False, "error": f"cannot import {path}"}
    colors = READERS[ext](Path(path).read_bytes())
    return {"ok": bool(colors), "colors": colors, "count": len(colors)}


# -- palette from frame ---------------------------------------------------

def palette_from_pixels(pixels, colors=8, iterations=24, seed=7):
    """Deterministic k-means palette with share + HSV + DeltaE spread."""
    pts = [tuple(int(c) for c in p[:3]) for p in pixels]
    if not pts:
        return []
    rng = random.Random(seed)
    centers = [pts[rng.randrange(len(pts))]]
    while len(centers) < min(colors, len(set(pts))):
        dists = [min(sum((a - b) ** 2 for a, b in zip(p, c))
                     for c in centers) for p in pts[:: max(1, len(pts) // 400)]]
        sample = pts[:: max(1, len(pts) // 400)]
        total = sum(dists) or 1
        pick, acc = rng.random() * total, 0
        for p, d in zip(sample, dists):
            acc += d
            if acc >= pick:
                centers.append(p)
                break
        else:
            centers.append(sample[-1])
    assign = [0] * len(pts)
    for _ in range(iterations):
        for i, p in enumerate(pts):
            assign[i] = min(range(len(centers)),
                            key=lambda k: sum((a - b) ** 2
                                              for a, b in zip(p, centers[k])))
        new = []
        for k in range(len(centers)):
            members = [pts[i] for i in range(len(pts)) if assign[i] == k]
            new.append(tuple(sum(m[c] for m in members) // len(members)
                             for c in range(3)) if members else centers[k])
        if new == centers:
            break
        centers = new
    out = []
    for k, c in enumerate(centers):
        share = assign.count(k) / len(pts)
        if share == 0:
            continue
        h, s, v = rgb_to_hsv(c)
        out.append({"hex": rgb_to_hex(c), "rgb": list(c),
                    "hsv": [round(h, 4), round(s, 4), round(v, 4)],
                    "share": round(share, 4),
                    "name": f"frame-{k + 1}"})
    return sorted(out, key=lambda c: -c["share"])


def palette_from_image(path: str, colors=8) -> dict:
    try:
        from PIL import Image
    except ImportError:
        return {"ok": False, "error": "Pillow not installed: "
                "pip install Pillow (or use palette_from_pixels)"}
    try:
        img = Image.open(path).convert("RGB")
    except Exception as exc:
        return {"ok": False, "error": f"cannot open image: {exc}"}
    img.thumbnail((160, 160))
    palette = palette_from_pixels(list(img.getdata()), colors=colors)
    return {"ok": True, "source": path, "palette": palette,
            "method": "deterministic k-means++ on downscaled frame"}


# -- colour search + RL feedback -------------------------------------------

_HUES = {"red": 0.0, "rosso": 0.0, "orange": 1 / 12, "arancione": 1 / 12,
         "yellow": 1 / 6, "giallo": 1 / 6, "green": 1 / 3, "verde": 1 / 3,
         "cyan": 0.5, "blue": 2 / 3, "blu": 2 / 3, "purple": 0.75,
         "viola": 0.75, "pink": 0.92, "rosa": 0.92}


def parse_color_request(text: str) -> dict:
    """'blu desaturato', 'red vivid but faded' -> HSV target + weights."""
    t = text.lower()
    hue = next((v for k, v in _HUES.items() if k in t), None)
    sat, val = 0.75, 0.85
    if any(w in t for w in ("desatur", "sbiadit", "faded", "muted",
                            "pastel", "spento")):
        sat = 0.32
    vivid = [w for w in ("acceso", "vivid", "saturo", "elettrico",
                         "electric", "neon") if w in t and
             f"non {w}" not in t and f"not {w}" not in t]
    if vivid and sat > 0.4:
        sat = 0.95
    if any(w in t for w in ("scuro", "dark", "profondo")):
        val = 0.42
    if any(w in t for w in ("chiaro", "light", "luminoso", "bright")):
        val = 0.96
    return {"hue": hue, "saturation": sat, "value": val, "text": text}


def color_score(rgb, target: dict) -> dict:
    """Mathematical score in [0,1]: hue/sat/value Gaussian terms."""
    h, s, v = rgb_to_hsv(rgb)
    terms = {}
    if target.get("hue") is not None:
        dh = min(abs(h - target["hue"]), 1 - abs(h - target["hue"]))
        terms["hue"] = math.exp(-(dh / 0.09) ** 2)
    terms["saturation"] = math.exp(
        -((s - target["saturation"]) / 0.22) ** 2)
    terms["value"] = math.exp(-((v - target["value"]) / 0.25) ** 2)
    weights = {"hue": 0.5, "saturation": 0.3, "value": 0.2}
    total_w = sum(weights[k] for k in terms)
    score = sum(weights[k] * terms[k] for k in terms) / total_w
    return {"score": round(score, 4),
            "terms": {k: round(v, 4) for k, v in terms.items()},
            "hsv": [round(h, 4), round(s, 4), round(v, 4)]}


class PaletteRL:
    """Bandit + Q-learning over HSV nudges, learned from feedback.

    Actions adjust (dH, dS, dV). Reward: yes +1, almost +0.35,
    no -1 (plus score delta). UCB exploration; state = rounded
    (hue sector, sat band, value band). Persists to JSON.
    """
    ACTIONS = [(0, ds, dv) for ds in (-0.18, -0.08, 0, 0.08, 0.18)
               for dv in (-0.12, 0, 0.12)] + \
              [(dh, 0, 0) for dh in (-0.03, 0.03)]

    def __init__(self, path: str | None = None):
        self.path = Path(path).expanduser() if path else \
            Path.home() / ".vtool" / "palette_rl.json"
        self.q: dict[str, list[float]] = {}
        self.n: dict[str, list[int]] = {}
        self.steps = 0
        self.load()

    def _state(self, rgb) -> str:
        h, s, v = rgb_to_hsv(rgb)
        return f"{int(h * 12) % 12}:{int(s * 4)}:{int(v * 4)}"

    def _ensure(self, state):
        if state not in self.q:
            self.q[state] = [0.0] * len(self.ACTIONS)
            self.n[state] = [0] * len(self.ACTIONS)

    def propose(self, base_rgb, target: dict, explore=True) -> dict:
        state = self._state(base_rgb)
        self._ensure(state)
        total = sum(self.n[state]) + 1
        best, best_val = 0, -1e9
        h, s, v = rgb_to_hsv(base_rgb)
        for i, (dh, ds, dv) in enumerate(self.ACTIONS):
            cand = hsv_to_rgb(h + dh, s + ds, v + dv)
            ucb = 0.35 * math.sqrt(math.log(total + 1) /
                                   (self.n[state][i] + 1)) if explore else 0
            value = self.q[state][i] + ucb + \
                0.6 * color_score(cand, target)["score"]
            if value > best_val:
                best, best_val = i, value
        dh, ds, dv = self.ACTIONS[best]
        cand = hsv_to_rgb(h + dh, s + ds, v + dv)
        return {"hex": rgb_to_hex(cand), "rgb": list(cand),
                "action": best, "adjust_hsv": [dh, ds, dv],
                "state": state, **color_score(cand, target),
                "delta_e_from_base": delta_e(base_rgb, cand),
                "ask": "yes / no / almost?"}

    def feedback(self, base_rgb, proposal: dict, answer: str,
                 target: dict, alpha=0.35, gamma=0.6) -> dict:
        reward = {"yes": 1.0, "si": 1.0, "sì": 1.0, "almost": 0.35,
                  "quasi": 0.35, "no": -1.0}.get(answer.lower().strip())
        if reward is None:
            return {"ok": False, "error": "answer must be yes/no/almost"}
        state, action = proposal["state"], proposal["action"]
        self._ensure(state)
        cand = tuple(proposal["rgb"])
        shaped = reward + 0.5 * (color_score(cand, target)["score"] -
                                 color_score(base_rgb, target)["score"])
        next_state = self._state(cand)
        self._ensure(next_state)
        td = shaped + gamma * max(self.q[next_state]) - self.q[state][action]
        self.q[state][action] += alpha * td
        self.n[state][action] += 1
        self.steps += 1
        self.save()
        nxt = cand if answer.lower() not in ("yes", "si", "sì") else base_rgb
        return {"ok": True, "reward": round(shaped, 4),
                "td_error": round(td, 4), "steps": self.steps,
                "accepted": reward == 1.0,
                "next_base": rgb_to_hex(nxt),
                "next_proposal": None if reward == 1.0 else
                self.propose(nxt, target)}

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(
            {"q": self.q, "n": self.n, "steps": self.steps}))

    def load(self):
        try:
            data = json.loads(self.path.read_text())
            self.q, self.n = data["q"], data["n"]
            self.steps = data.get("steps", 0)
        except Exception:
            pass


def find_color(request: str, base_hex: str | None = None,
               rl: PaletteRL | None = None) -> dict:
    target = parse_color_request(request)
    if base_hex:
        base = hex_to_rgb(base_hex)
    elif target["hue"] is not None:
        base = hsv_to_rgb(target["hue"], 0.85, 0.9)
    else:
        base = (128, 128, 128)
    rl = rl or PaletteRL()
    proposal = rl.propose(base, target)
    return {"request": request, "target": target,
            "base": rgb_to_hex(base), "proposal": proposal,
            "note": "Reply yes/no/almost; the RL policy updates its "
                    "Q-values and proposes a closer colour."}


# -- hand-drawn assist (non-generative) -------------------------------------

def stabilize_stroke(points, iterations=2) -> dict:
    """Chaikin smoothing of the artist's own points (no generation)."""
    pts = [(float(x), float(y)) for x, y in points]
    if len(pts) < 3:
        return {"ok": False, "error": "need at least 3 points"}
    for _ in range(max(0, iterations)):
        out = [pts[0]]
        for a, b in zip(pts, pts[1:]):
            out.append((0.75 * a[0] + 0.25 * b[0],
                        0.75 * a[1] + 0.25 * b[1]))
            out.append((0.25 * a[0] + 0.75 * b[0],
                        0.25 * a[1] + 0.75 * b[1]))
        out.append(pts[-1])
        pts = out
    return {"ok": True, "points": [[round(x, 2), round(y, 2)]
                                   for x, y in pts],
            "method": "Chaikin corner-cutting on artist points only"}


def timing_plan(frames: int, fps=12, holds=None) -> dict:
    """Exposure sheet plan: drawings on ones/twos with hold frames."""
    if frames <= 0 or fps <= 0:
        return {"ok": False, "error": "frames/fps must be > 0"}
    holds = set(holds or [])
    rows, drawing = [], 0
    for f in range(1, frames + 1):
        new = f % 2 == 1 and f not in holds
        if new:
            drawing += 1
        rows.append({"frame": f, "drawing": drawing,
                     "exposure": "new" if new else "hold",
                     "time_s": round((f - 1) / fps, 3)})
    return {"ok": True, "fps": fps, "frames": frames,
            "drawings": drawing, "duration_s": round(frames / fps, 3),
            "xsheet": rows}


def xsheet_csv(plan: dict) -> str:
    lines = ["frame,drawing,exposure,time_s"]
    for r in plan.get("xsheet", []):
        lines.append(f"{r['frame']},{r['drawing']},{r['exposure']},"
                     f"{r['time_s']}")
    return "\n".join(lines) + "\n"


def onion_skin_plan(current: int, total: int, before=2, after=1) -> dict:
    layers = []
    for d in range(-before, after + 1):
        f = current + d
        if 1 <= f <= total:
            layers.append({"frame": f, "offset": d,
                           "opacity": 1.0 if d == 0 else
                           round(0.45 / abs(d), 3),
                           "tint": "none" if d == 0 else
                           "red" if d < 0 else "green"})
    return {"current": current, "layers": layers}


def perspective_guides(width=1920, height=1080, horizon=0.45,
                       vanishing=(0.5,)) -> dict:
    hy = round(height * horizon)
    lines = []
    for vx in vanishing:
        x = round(width * vx)
        for start_x in range(0, width + 1, width // 8):
            lines.append({"from": [start_x, height], "to": [x, hy]})
            lines.append({"from": [start_x, 0], "to": [x, hy]})
    return {"width": width, "height": height, "horizon_y": hy,
            "vanishing_points": [[round(width * v), hy]
                                 for v in vanishing],
            "guide_lines": lines,
            "note": "Guides only: the artist draws every line."}


def project_bundle(app: str, dest: str, colors, frames=24, fps=12) -> dict:
    """Zip bundle each app can import: palette(s)+xsheet+manifest."""
    app = app.lower().replace(" ", "_")
    if app not in APPS:
        return {"ok": False, "error": f"app must be one of {sorted(APPS)}"}
    plan = timing_plan(frames, fps)
    manifest = {"app": app, "palette_formats": APPS[app]["palette"],
                "project": APPS[app]["project"], "note": APPS[app]["note"],
                "colors": colors, "frames": frames, "fps": fps,
                "generative": False}
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", json.dumps(manifest, indent=2))
        zf.writestr("xsheet.csv", xsheet_csv(plan))
        for ext in APPS[app]["palette"]:
            zf.writestr(f"palette{ext}", WRITERS[ext](colors))
        zf.writestr("README.txt",
                    f"Import palette{APPS[app]['palette'][0]} in your app; "
                    f"draw frames by hand using xsheet.csv timing.\n"
                    f"{APPS[app]['note']}\n")
    return {"ok": True, "path": dest, "app": app, "manifest": manifest}
