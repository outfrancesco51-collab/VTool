"""6.5.1.0: dynamic vision weight, A/B logging, single version."""
import json
import pathlib
import tempfile
import unittest

import vtool
from vtool import ab_logging
from vtool.scoring import (BETA_WEIGHTS, beta_breakdown,
                           dynamic_beta_weights, vision_reliability)
from vtool.version import __version__ as VERSION

ROOT = pathlib.Path(__file__).resolve().parent.parent
CORPUS = [{"title": "gatto divertente", "channel": "pets"},
          {"title": "cane al parco", "channel": "pets"}]


class TestDynamicVisionWeight(unittest.TestCase):
    def test_unanalysed_vision_weight_is_zero_and_renormalised(self):
        w = dynamic_beta_weights({"title": "x"})
        self.assertEqual(w["visione"], 0.0)
        self.assertAlmostEqual(sum(w.values()), 1.0, places=9)
        self.assertGreater(w["bm25"], BETA_WEIGHTS["bm25"])

    def test_analysed_vision_weight_grows_with_reliability(self):
        weak = dynamic_beta_weights({"vision_signal": 0.8})
        strong = dynamic_beta_weights({
            "vision_signal": 0.8, "vision_analyzed": True,
            "vision_confidence": 1.0,
            "detections": [{"label": "cat"}] * 5})
        self.assertGreater(weak["visione"], BETA_WEIGHTS["visione"])
        self.assertGreater(strong["visione"], weak["visione"])
        self.assertLessEqual(strong["visione"], 0.12)
        self.assertAlmostEqual(sum(strong.values()), 1.0, places=9)

    def test_reliability_bounds(self):
        self.assertEqual(vision_reliability({}), 0.0)
        self.assertEqual(vision_reliability(
            {"vision_signal": None, "detections": []}), 0.0)
        r = vision_reliability({"vision_analyzed": True,
                                "vision_confidence": 5.0,
                                "detections": [1] * 99})
        self.assertLessEqual(r, 1.0)

    def test_breakdown_reports_dynamic_weights(self):
        result = dict(CORPUS[0], vision_signal=0.9,
                      vision_analyzed=True, vision_confidence=0.9,
                      detections=[{"label": "cat"}] * 3)
        b = beta_breakdown("gatto", result, CORPUS + [result])
        self.assertGreater(b["pesi"]["visione"], 0.05)
        self.assertEqual(b["pesi_base"]["visione"], 0.05)
        self.assertGreater(b["visione_affidabilita"], 0.5)
        self.assertAlmostEqual(sum(b["pesi"].values()), 1.0, places=3)

    def test_analysed_thumbnail_can_outrank_unanalysed_twin(self):
        base = {"title": "gatto divertente", "channel": "pets",
                "views": 1000}
        analysed = dict(base, vision_signal=1.0, vision_analyzed=True,
                        vision_confidence=1.0,
                        detections=[{"label": "cat"}] * 5)
        corpus = [base, analysed]
        a = beta_breakdown("gatto", analysed, corpus)["finale"]
        u = beta_breakdown("gatto", base, corpus)["finale"]
        self.assertGreater(a, u)


class TestABLogging(unittest.TestCase):
    def test_log_and_aggregate_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "ab.jsonl"
            stable = {"finale": 0.40, "componenti": {"testo": 0.5}}
            beta = {"finale": 0.62, "componenti": {"testo": 0.7}}
            rec = ab_logging.log_ab_comparison(
                stable, beta, query="gatto segreto", result_id="v1",
                reward=1.0, path=path, timestamp=1.0)
            self.assertEqual(rec["vincitore"], "beta")
            self.assertNotIn("query", rec)  # privacy: hash only
            self.assertNotIn("gatto segreto",
                             path.read_text(encoding="utf-8"))
            ab_logging.log_ab_comparison(beta, stable, result_id="v2",
                                         reward=0.0, path=path)
            agg = ab_logging.aggregate_ab(path=path)
            self.assertEqual(agg["n"], 2)
            self.assertEqual(agg["vittorie"]["beta"], 1)
            self.assertEqual(agg["vittorie"]["stable"], 1)
            self.assertEqual(agg["reward_medio_per_vincitore"]["beta"],
                             1.0)

    def test_corrupt_lines_and_missing_file_are_tolerated(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "ab.jsonl"
            self.assertEqual(ab_logging.aggregate_ab(path=path)["n"], 0)
            path.write_text('not json\n{"delta": 0.2, '
                            '"vincitore": "beta"}\n\n',
                            encoding="utf-8")
            self.assertEqual(len(ab_logging.read_ab_log(path)), 1)

    def test_reward_is_clamped(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = ab_logging.log_ab_comparison(
                {"finale": 0.1}, {"finale": 0.2}, reward=7.5,
                path=pathlib.Path(tmp) / "a.jsonl")
            self.assertEqual(rec["reward"], 1.0)


class TestSingleVersion(unittest.TestCase):
    def test_version_is_6510_everywhere(self):
        self.assertEqual(VERSION, "6.5.1.0")
        self.assertEqual(vtool.__version__, VERSION)
        surfaces = {
            "installer/VTool.iss": VERSION,
            "installer/install.ps1": VERSION,
            "frontend/package.json": f'"version": "{VERSION}"',
            "frontend/src/pages/index.ts": f"VTool {VERSION}",
        }
        for rel, needle in surfaces.items():
            text = (ROOT / rel).read_text(encoding="utf-8",
                                          errors="replace")
            self.assertIn(needle, text, rel)
            self.assertNotIn("6.5.0.58", text, rel)

    def test_readme_language_selector_targets_exist(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        for code in ("de", "it", "fr", "es", "ar", "hi", "pt", "ja",
                     "zh"):
            name = f"README.{code}.md"
            self.assertIn(name, readme)
            self.assertTrue((ROOT / name).exists(), name)
            text = (ROOT / name).read_text(encoding="utf-8")
            self.assertIn("6.5.1.0", text, name)
            self.assertIn("README.md", text, name)


if __name__ == "__main__":
    unittest.main()
