"""Guard: the Vue UI stays black & white / neutral gray, professional.

Francy rejected the colored neon UI. Every hex color and hsl() in
frontend/src-vue must be neutral (r == g == b / saturation 0), and
themes.ts must only ship monochrome presets.
"""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "frontend" / "src-vue"


def _is_gray(hex6: str) -> bool:
    return hex6[0:2].lower() == hex6[2:4].lower() == hex6[4:6].lower()


class TestBlackWhiteDesign(unittest.TestCase):
    def test_no_saturated_hex_in_vue_ui(self):
        offenders = []
        for path in sorted(SRC.rglob("*")):
            if path.suffix not in {".vue", ".css", ".ts"}:
                continue
            text = path.read_text(encoding="utf-8")
            for m in re.finditer(r"#([0-9a-fA-F]{6})\b", text):
                if not _is_gray(m.group(1)):
                    offenders.append(f"{path.name}: #{m.group(1)}")
            for m in re.finditer(r"hsl\(\s*\d+\s+(\d+)%", text):
                if int(m.group(1)) != 0:
                    offenders.append(f"{path.name}: hsl saturation {m.group(1)}%")
            for m in re.finditer(
                    r"rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)", text):
                r, g, b = (int(x) for x in m.groups())
                if not (r == g == b):
                    offenders.append(f"{path.name}: rgb({r},{g},{b})")
        self.assertEqual(offenders, [])

    def test_themes_are_monochrome_presets(self):
        text = (SRC / "themes.ts").read_text(encoding="utf-8")
        for name in ("noir", "paper", "graphite", "silver", "pure",
                     "newsprint"):
            self.assertIn(f'name: "{name}"', text)
        for old in ("nebula", "sunset", "ocean", "forest", "rose",
                    "gold", "chatgpt-black"):
            self.assertNotIn(f'name: "{old}"', text)
        # Custom colors are forced to gray on apply.
        self.assertIn("toGray", text)

    def test_no_colored_gradients_or_orbs(self):
        css = (SRC / "style.css").read_text(encoding="utf-8")
        self.assertIn(".bg{display:none}", css)
        for m in re.finditer(r"linear-gradient\(([^)]*)\)", css):
            self.assertNotRegex(m.group(1), r"#[0-9a-fA-F]{6}")


if __name__ == "__main__":
    unittest.main()
