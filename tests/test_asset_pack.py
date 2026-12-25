"""Test per scripts/generate_asset_pack.py (stdlib, nessuna rete).

Usa target e texture piccoli per restare veloce: 8 MiB, texture 320x180.
"""

import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "generate_asset_pack.py"

_spec = importlib.util.spec_from_file_location("generate_asset_pack", SCRIPT)
asset_pack = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(asset_pack)

MIB = 1024 * 1024


class TestAssetPackPlan(unittest.TestCase):
    def test_plan_400mb_counts_and_budget(self):
        plan = asset_pack.plan_assets(400)
        by_category = {}
        for item in plan:
            by_category[item["category"]] = by_category.get(item["category"], 0) + 1
        self.assertGreaterEqual(by_category.get("lut", 0), 16)
        self.assertGreaterEqual(by_category.get("preset-effetti", 0), 20)
        self.assertGreaterEqual(by_category.get("preset-titoli", 0), 12)
        self.assertGreaterEqual(by_category.get("template-progetto", 0), 7)
        self.assertGreaterEqual(by_category.get("texture", 0), 14)
        self.assertGreaterEqual(by_category.get("sample-project", 0), 6)
        estimated = sum(item["estimated_bytes"] for item in plan)
        self.assertLessEqual(estimated, 400 * MIB)
        # il piano deve riempire il budget, non restare molto sotto
        self.assertGreater(estimated, 380 * MIB)
        paths = [item["path"] for item in plan]
        self.assertEqual(len(paths), len(set(paths)), "path duplicati nel piano")

    def test_parse_texture_size(self):
        self.assertEqual(asset_pack.parse_texture_size("3840x2160"), (3840, 2160))
        self.assertEqual(asset_pack.parse_texture_size((320, 180)), (320, 180))
        with self.assertRaises(ValueError):
            asset_pack.parse_texture_size("grande")


class TestAssetPackGenerate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.out = Path(cls._tmp.name) / "pack"
        cls.catalog = asset_pack.generate(
            cls.out, target_mb=8, seed=651, texture_size=(320, 180))

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_catalog_exists_and_hashes_match(self):
        catalog_path = self.out / "asset-catalog.json"
        self.assertTrue(catalog_path.is_file())
        on_disk = json.loads(catalog_path.read_text(encoding="utf-8"))
        self.assertEqual(on_disk["license"],
                         "MIT - asset originali generati da script VTool")
        self.assertEqual(on_disk["seed"], 651)
        assets_total = 0
        for asset in on_disk["assets"]:
            path = self.out / asset["path"]
            self.assertTrue(path.is_file(), asset["path"])
            data = path.read_bytes()
            self.assertEqual(len(data), asset["size_bytes"], asset["path"])
            self.assertEqual(hashlib.sha256(data).hexdigest(),
                             asset["sha256"], asset["path"])
            self.assertTrue(asset["category"])
            self.assertTrue(asset["tags"])
            assets_total += len(data)
        # total_bytes include il catalogo stesso e resta nel budget
        self.assertEqual(on_disk["total_bytes"],
                         assets_total + catalog_path.stat().st_size)
        self.assertLessEqual(on_disk["total_bytes"], 8 * MIB)
        self.assertTrue((self.out / "LICENSE-ASSETS.txt").is_file())

    def test_at_least_one_per_category(self):
        categories = {a["category"] for a in self.catalog["assets"]}
        for expected in ("lut", "preset-effetti", "preset-titoli",
                         "template-progetto", "texture", "sample-project"):
            self.assertIn(expected, categories)

    def test_lut_and_png_formats(self):
        lut = next(a for a in self.catalog["assets"] if a["category"] == "lut")
        lines = (self.out / lut["path"]).read_text(encoding="utf-8").splitlines()
        self.assertIn("LUT_3D_SIZE 33", lines)
        data_lines = [ln for ln in lines
                      if ln and ln[0].isdigit() and len(ln.split()) == 3]
        self.assertEqual(len(data_lines), 33 ** 3)
        texture = next(a for a in self.catalog["assets"]
                       if a["category"] == "texture")
        head = (self.out / texture["path"]).read_bytes()[:8]
        self.assertEqual(head, b"\x89PNG\r\n\x1a\n")
        template = next(a for a in self.catalog["assets"]
                        if a["category"] == "template-progetto")
        project = json.loads((self.out / template["path"]).read_text(encoding="utf-8"))
        self.assertEqual(project["format"], "vtoolproj")
        self.assertTrue(project["tracks"])
        self.assertTrue(project["markers"])

    def test_determinism_same_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            again = asset_pack.generate(
                Path(tmp) / "pack", target_mb=8, seed=651,
                texture_size=(320, 180))
        first = {a["path"]: a["sha256"] for a in self.catalog["assets"]}
        second = {a["path"]: a["sha256"] for a in again["assets"]}
        self.assertEqual(first, second)
        self.assertEqual(self.catalog["total_bytes"], again["total_bytes"])

    def test_dry_run_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "non-deve-esistere"
            result = subprocess.run(
                [sys.executable, str(SCRIPT), "--dry-run", "--target-mb", "400",
                 "--out-dir", str(out)],
                capture_output=True, text=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("DRY-RUN", result.stdout)
            self.assertIn("TOTALE", result.stdout)
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
