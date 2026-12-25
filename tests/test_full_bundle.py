"""Test del bundle completo VTool (manifest + scripts/build_full_bundle.py).

Solo libreria standard, nessun download: la selezione a budget e il dry-run
sono verificati in locale, i componenti reali li misura la CI.
"""

import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_ROOT / "packaging" / "full-bundle-manifest.json"
SCRIPT_PATH = REPO_ROOT / "scripts" / "build_full_bundle.py"
BUDGET = 2147483648


def _load_builder():
    spec = importlib.util.spec_from_file_location("build_full_bundle", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


builder = _load_builder()


def _component(comp_id, size, required=True, priority=0, platforms=("all",)):
    return {
        "id": comp_id,
        "name": comp_id,
        "platforms": list(platforms),
        "url": None,
        "dest": comp_id,
        "size_estimate_bytes": size,
        "license": "MIT",
        "source": "test",
        "sha256": "record-on-first-build",
        "required": required,
        "priority": priority,
        "notes": "test",
    }


class ManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        cls.components = cls.manifest["components"]
        cls.by_id = {c["id"]: c for c in cls.components}

    def test_manifest_valido_e_budget(self):
        self.assertEqual(self.manifest["budget_bytes_default"], BUDGET)
        self.assertIn("version", self.manifest)
        loaded = builder.load_manifest(MANIFEST_PATH)
        self.assertEqual(len(loaded["components"]), len(self.components))

    def test_campi_obbligatori_ogni_componente(self):
        required_fields = {
            "id", "name", "platforms", "dest", "size_estimate_bytes",
            "license", "source", "sha256", "required", "priority", "notes",
        }
        ids = [c["id"] for c in self.components]
        self.assertEqual(len(ids), len(set(ids)), "id componenti duplicati")
        for comp in self.components:
            self.assertTrue(required_fields.issubset(comp.keys()), comp["id"])
            self.assertTrue(
                "url" in comp or "urls" in comp or "downloads" in comp, comp["id"]
            )
            self.assertIsInstance(comp["size_estimate_bytes"], int)
            self.assertGreater(comp["size_estimate_bytes"], 0)
            self.assertTrue(comp["platforms"])
            self.assertTrue(comp["license"])
            self.assertTrue(comp["source"])

    def test_componenti_required_e_optional_attesi(self):
        for comp_id in (
            "vtool-core", "ffmpeg", "qwen2.5-1.5b-instruct-gguf",
            "whisper-ggml-small-q5_1", "u2net-onnx", "generated-assets", "fonts",
        ):
            self.assertIn(comp_id, self.by_id)
            self.assertTrue(self.by_id[comp_id]["required"], comp_id)
        self.assertIn("realesrgan-ncnn-vulkan", self.by_id)
        self.assertFalse(self.by_id["realesrgan-ncnn-vulkan"]["required"])

    def test_licenze_e_divieti(self):
        self.assertIn("LGPL", self.by_id["ffmpeg"]["license"])
        self.assertIn("libx264", self.by_id["ffmpeg"]["notes"])
        self.assertEqual(self.by_id["qwen2.5-1.5b-instruct-gguf"]["license"], "Apache-2.0")
        self.assertEqual(self.by_id["whisper-ggml-small-q5_1"]["license"], "MIT")
        self.assertEqual(self.by_id["u2net-onnx"]["license"], "Apache-2.0")
        self.assertIn("bria-rmbg", self.by_id["u2net-onnx"]["notes"])
        self.assertIn("OFL", self.by_id["fonts"]["license"])
        # Ogni famiglia font deve portare il suo OFL.txt.
        font_dests = [d["dest"] for d in self.by_id["fonts"]["downloads"]]
        self.assertEqual(sum(1 for d in font_dests if d.endswith("OFL.txt")), 6)
        self.assertEqual(sum(1 for d in font_dests if d.endswith(".ttf")), 6)

    def test_stima_required_windows_sotto_budget_con_margine(self):
        for platform in ("windows", "linux"):
            selected, excluded, total = builder.select_components(
                self.components, platform, BUDGET
            )
            required_total = sum(
                c["_estimate_bytes"] for c in selected if c["required"]
            )
            self.assertLess(required_total, BUDGET, platform)
            self.assertLessEqual(total, BUDGET, platform)
            self.assertGreater(BUDGET - total, 0, platform)
            selected_ids = {c["id"] for c in selected}
            for comp in self.components:
                if comp["required"] and (
                    "all" in comp["platforms"] or platform in comp["platforms"]
                ):
                    self.assertIn(comp["id"], selected_ids)


class SelectComponentsTests(unittest.TestCase):
    def test_required_inclusi_optional_greedy_per_priorita(self):
        components = [
            _component("core", 100, required=True, priority=100),
            _component("opt-bassa", 50, required=False, priority=1),
            _component("opt-alta", 60, required=False, priority=10),
        ]
        selected, excluded, total = builder.select_components(components, "windows", 170)
        self.assertEqual({c["id"] for c in selected}, {"core", "opt-alta"})
        self.assertEqual([c["id"] for c in excluded], ["opt-bassa"])
        self.assertEqual(total, 160)
        self.assertLessEqual(total, 170)

    def test_optional_escluso_se_non_ci_sta(self):
        components = [
            _component("core", 900, required=True),
            _component("extra", 200, required=False, priority=5),
        ]
        selected, excluded, total = builder.select_components(components, "linux", 1000)
        self.assertEqual([c["id"] for c in selected], ["core"])
        self.assertEqual([c["id"] for c in excluded], ["extra"])
        self.assertEqual(total, 900)
        self.assertIn("_excluded_reason", excluded[0])

    def test_required_oltre_budget_solleva_value_error(self):
        components = [
            _component("core", 600, required=True),
            _component("modello", 600, required=True),
        ]
        with self.assertRaises(ValueError):
            builder.select_components(components, "windows", 1000)

    def test_filtro_piattaforma_e_stima_per_piattaforma(self):
        ffmpeg_like = _component("ffmpeg", 180, platforms=("windows", "linux"))
        ffmpeg_like["size_estimate_bytes_by_platform"] = {"windows": 180, "linux": 170}
        win_only = _component("win-only", 10, platforms=("windows",))
        selected, excluded, total = builder.select_components(
            [ffmpeg_like, win_only], "linux", 1000
        )
        self.assertEqual([c["id"] for c in selected], ["ffmpeg"])
        self.assertEqual(total, 170)
        self.assertEqual([c["id"] for c in excluded], ["win-only"])


class UtilityTests(unittest.TestCase):
    def test_human_size(self):
        self.assertEqual(builder.human_size(0), "0 B")
        self.assertEqual(builder.human_size(512), "512 B")
        self.assertEqual(builder.human_size(1024), "1.00 KiB")
        self.assertEqual(builder.human_size(153 * 1024 * 1024), "153.00 MiB")
        self.assertEqual(builder.human_size(BUDGET), "2.00 GiB")
        self.assertTrue(builder.human_size(-2048).startswith("-"))

    def test_sha256_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dati.bin"
            path.write_bytes(b"abc")
            self.assertEqual(
                builder.sha256_file(path),
                hashlib.sha256(b"abc").hexdigest(),
            )

    def test_asset_generati_dichiarati(self):
        self.assertGreaterEqual(len(builder.LUT_TRANSFORMS), 24)
        self.assertEqual(len(builder.TEXTURE_SPECS), 6)
        self.assertEqual(builder.TEXTURE_WIDTH, 3840)
        self.assertEqual(builder.TEXTURE_HEIGHT, 2160)


class DryRunTests(unittest.TestCase):
    def _dry_run(self, platform):
        return subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "--dry-run", "--platform", platform],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def test_dry_run_windows(self):
        result = self._dry_run("windows")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Totale stimato", result.stdout)
        self.assertIn("Margine sotto budget", result.stdout)
        self.assertIn("ffmpeg", result.stdout)
        self.assertIn("Dry-run", result.stdout)

    def test_dry_run_linux(self):
        result = self._dry_run("linux")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Totale stimato", result.stdout)
        self.assertIn("Margine sotto budget", result.stdout)


if __name__ == "__main__":
    unittest.main()
