import tempfile
import unittest
from pathlib import Path

from vtool import __version__
from vtool.advanced_search import (canonical_url, detect_intent,
                                   fuse_rankings, search_plan)
from vtool.agent_loop import LoopBudget, plan_steps, run_loop
from vtool.all_in_one import (asset_manifest, codegen, list_tools,
                              mod_scan, palette_from_rgb, perf_math,
                              save_backup_plan)
from vtool.hardware import HardwareProfile, catalog_for, plan_model


class TestV65(unittest.TestCase):
    def test_version(self):
        self.assertEqual(__version__, "6.5.1.0")

    def test_hardware_6gb(self):
        plan = plan_model(8.0, HardwareProfile(vram_gb=6, ram_gb=16))
        self.assertTrue(plan["chosen"]["fits"])
        self.assertFalse(plan["is_measurement"])
        big = plan_model(30.5, HardwareProfile(vram_gb=6, ram_gb=32))
        self.assertLess(big["chosen"]["gpu_layers_fraction"], 1.0)

    def test_catalog(self):
        ids = [m["id"] for m in catalog_for(HardwareProfile())]
        self.assertTrue(any("Qwen3-Coder" in i for i in ids))
        self.assertIn("custom", ids)

    def test_tools_and_game(self):
        self.assertGreaterEqual(list_tools()["count"], 8)
        self.assertEqual(perf_math(60)["verdict"], "smooth")
        self.assertFalse(perf_math(0)["ok"])
        pal = palette_from_rgb([(255, 0, 0)] * 10 + [(0, 0, 255)] * 5)
        self.assertEqual(pal[0]["share"], 0.667)
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "a.txt").write_text("x")
            Path(tmp, "b.txt").write_text("x")
            Path(tmp, "m.py").write_text("import os; os.system('x')")
            man = asset_manifest(tmp)
            self.assertEqual(man["files"], 3)
            self.assertEqual(len(man["duplicates"]), 1)
            self.assertIn("m.py", mod_scan(tmp)["review_scripts"])
            self.assertFalse(save_backup_plan(tmp, "dest")["executed"])

    def test_codegen_prompt_only_honest(self):
        out = codegen("fibonacci", service=object())
        self.assertIn("fibonacci", out["prompt"]["user"])
        self.assertFalse(out["executed"])

    def test_agent_loop_budgets(self):
        out = run_loop("cerca un video gameplay e genera codice",
                       LoopBudget(max_steps=8))
        self.assertEqual(out["stopped"], "completed")
        self.assertGreaterEqual(out["steps_run"], 3)
        capped = run_loop("cerca video", LoopBudget(max_steps=1))
        self.assertEqual(capped["steps_run"], 1)
        self.assertTrue(plan_steps("modello qwen vram"))

    def test_advanced_search(self):
        self.assertEqual(detect_intent("ets2 mod gameplay"), "game")
        self.assertEqual(detect_intent("python code script"), "code")
        self.assertEqual(
            canonical_url("https://www.youtube.com/watch?v=abc&utm=x"),
            "youtube.com/watch?v=abc")
        fused = fuse_rankings([
            [{"url": "https://a.com/1", "title": "A"},
             {"url": "https://b.com/2", "title": "B"}],
            [{"url": "https://www.a.com/1", "title": "A2"}]])
        self.assertEqual(len(fused), 2)
        self.assertEqual(fused[0]["title"], "A")
        plan = search_plan("lyon among us gameplay")
        self.assertEqual(plan["intent"], "game")
        self.assertTrue(plan["providers"])

    def test_vision_legacy_still_exported(self):
        from vtool import vision
        for name in ("analyze_thumbnail", "query_relevance", "_nms",
                     "describe_scene", "available"):
            self.assertTrue(hasattr(vision, name), name)
        self.assertTrue(hasattr(vision, "VToolVision1"))


if __name__ == "__main__":
    unittest.main()
