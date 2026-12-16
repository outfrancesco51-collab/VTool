import tempfile
import unittest
from pathlib import Path

from vtool.animation import (PaletteRL, color_score, delta_e, export_palette,
                             find_color, hex_to_rgb, import_palette,
                             onion_skin_plan, palette_from_pixels,
                             parse_color_request, perspective_guides,
                             project_bundle, read_aco, read_ase, read_gpl,
                             read_swatches, stabilize_stroke, timing_plan,
                             write_aco, write_ase, write_gpl,
                             write_swatches, xsheet_csv)

COLORS = [{"hex": "#c0392b", "name": "faded red"},
          {"hex": "#2e5f8a", "name": "desat blue"},
          {"hex": "#f1c40f", "name": "yellow"}]


class TestAnimation(unittest.TestCase):
    def test_palette_formats_roundtrip(self):
        for writer, reader in ((write_gpl, read_gpl), (write_aco, read_aco),
                               (write_ase, read_ase),
                               (write_swatches, read_swatches)):
            back = reader(writer(COLORS))
            self.assertEqual([c["hex"] for c in back],
                             [c["hex"] for c in COLORS], writer.__name__)
        with tempfile.TemporaryDirectory() as tmp:
            for ext in (".gpl", ".aco", ".ase", ".swatches"):
                dest = str(Path(tmp) / f"pal{ext}")
                self.assertTrue(export_palette(COLORS, dest)["ok"])
                self.assertEqual(import_palette(dest)["count"], 3)
            self.assertFalse(export_palette(COLORS, tmp + "/x.xyz")["ok"])

    def test_frame_palette_and_delta_e(self):
        pixels = [(200, 30, 30)] * 60 + [(30, 60, 160)] * 40
        pal = palette_from_pixels(pixels, colors=2)
        self.assertEqual(len(pal), 2)
        self.assertAlmostEqual(pal[0]["share"], 0.6, places=2)
        self.assertEqual(delta_e((0, 0, 0), (0, 0, 0)), 0)
        self.assertGreater(delta_e((255, 0, 0), (0, 0, 255)), 50)

    def test_color_request_desaturated_blue(self):
        target = parse_color_request("blu desaturato non elettrico")
        self.assertAlmostEqual(target["hue"], 2 / 3)
        self.assertLess(target["saturation"], 0.4)
        vivid = color_score(hex_to_rgb("#0044ff"), target)["score"]
        muted = color_score(hex_to_rgb("#5b7fa6"), target)["score"]
        self.assertGreater(muted, vivid)

    def test_rl_feedback_learns(self):
        with tempfile.TemporaryDirectory() as tmp:
            rl = PaletteRL(str(Path(tmp) / "rl.json"))
            out = find_color("rosso acceso ma sbiadito", rl=rl)
            prop, target = out["proposal"], out["target"]
            base = hex_to_rgb(out["base"])
            fb = rl.feedback(base, prop, "quasi", target)
            self.assertTrue(fb["ok"])
            self.assertGreater(fb["reward"], 0)
            self.assertIsNotNone(fb["next_proposal"])
            fb2 = rl.feedback(base, prop, "no", target)
            self.assertLess(fb2["reward"], 0.2)
            self.assertEqual(PaletteRL(str(Path(tmp) / "rl.json")).steps, 2)
            self.assertFalse(rl.feedback(base, prop, "boh", target)["ok"])

    def test_hand_drawn_assist_and_bundle(self):
        stroke = stabilize_stroke([(0, 0), (10, 5), (20, 0), (30, 5)])
        self.assertTrue(stroke["ok"])
        self.assertGreater(len(stroke["points"]), 4)
        plan = timing_plan(24, fps=12)
        self.assertEqual(plan["drawings"], 12)
        self.assertIn("frame,drawing", xsheet_csv(plan))
        self.assertEqual(len(onion_skin_plan(5, 24)["layers"]), 4)
        self.assertTrue(perspective_guides()["guide_lines"])
        with tempfile.TemporaryDirectory() as tmp:
            for app in ("opentoonz", "clip_studio_paint", "procreate",
                        "photoshop"):
                dest = str(Path(tmp) / f"{app}.zip")
                out = project_bundle(app, dest, COLORS)
                self.assertTrue(out["ok"], app)
                self.assertFalse(out["manifest"]["generative"])


if __name__ == "__main__":
    unittest.main()
