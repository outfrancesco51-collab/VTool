"""Test native_bridge: fallback Python sempre, binario C++ se compilabile.

La compilazione e' tollerante: senza g++/cmake (o se la build fallisce)
i test nativi vengono saltati, quelli sul fallback girano comunque.
"""
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vtool import native_bridge as nb

PY = {"prefer_native": False}  # forza il fallback Python


class TestFallback(unittest.TestCase):
    def test_dhash_extremes(self):
        dec = [[200 - x * 20 for x in range(9)] for _ in range(8)]
        inc = [[x * 20 for x in range(9)] for _ in range(8)]
        self.assertEqual(nb.dhash(dec, **PY), 0xFFFFFFFFFFFFFFFF)
        self.assertEqual(nb.dhash(inc, **PY), 0)
        self.assertEqual(nb.hamming(nb.dhash(dec, **PY),
                                    nb.dhash(inc, **PY), **PY), 64)

    def test_ahash_half_and_uniform(self):
        half = [[255 if x < 4 else 0 for x in range(8)] for _ in range(8)]
        self.assertEqual(nb.ahash(half, **PY), 0xF0F0F0F0F0F0F0F0)
        self.assertEqual(nb.ahash([[128] * 8] * 8, **PY), 0)

    def test_flat_pixels_and_validation(self):
        flat = [255 - i for i in range(72)]
        self.assertEqual(nb.dhash(flat, 9, 8, **PY),
                         nb.dhash([flat[i * 9:(i + 1) * 9]
                                   for i in range(8)], **PY))
        with self.assertRaises(ValueError):
            nb.dhash(flat, 9, 7, **PY)
        with self.assertRaises(ValueError):
            nb.dhash(flat, 9, 8, hash_size=9, **PY)
        with self.assertRaises(ValueError):
            nb.dhash([[1, 2], [3]], **PY)

    def test_cosine_and_topk(self):
        self.assertAlmostEqual(nb.cosine([1, 0], [1, 1], **PY), 2 ** -0.5)
        self.assertEqual(nb.cosine([1, 0], [0, 0], **PY), 0.0)
        with self.assertRaises(ValueError):
            nb.cosine([1], [1, 2], **PY)
        vecs = [[1, 0], [0, 1], [1, 0], [2, 2]]
        top = nb.topk_cosine([1, 0], vecs, k=3, **PY)
        self.assertEqual([i for i, _ in top], [0, 2, 3])  # tie -> indice basso
        self.assertEqual(len(nb.topk_cosine([1, 0], vecs, k=99, **PY)), 4)
        self.assertEqual(nb.topk_cosine([1, 0], vecs, k=0, **PY), [])
        self.assertEqual(nb.topk_cosine([1, 0], [], **PY), [])

    def test_nearest_hashes(self):
        near = nb.nearest_hashes(0xFF, [0xFF, 0xFE, 0x00, 0x0F], k=2, **PY)
        self.assertEqual(near, [(0, 0), (1, 1)])
        self.assertEqual(nb.hamming("0xff", "0xfe", **PY), 1)

    def test_absent_binary_falls_back(self):
        rows = [[(x * 30 + y * 7) % 256 for x in range(20)]
                for y in range(15)]
        with mock.patch.object(nb, "find_binary", return_value=None):
            self.assertEqual(nb.dhash(rows), nb.dhash(rows, **PY))
            self.assertEqual(nb.topk_cosine([1, 0], [[1, 0], [0, 1]], k=1),
                             [(0, 1.0)])
        self.assertIsNone(nb._run_native({"op": "hamming", "a": 1, "b": 2},
                                         binary=Path("/nonexistent/x")))


class TestNativeBinary(unittest.TestCase):
    """Compila native/ in una tmpdir; skip tollerante senza toolchain."""

    binary = None

    @classmethod
    def setUpClass(cls):
        if not (shutil.which("g++") or shutil.which("c++")
                or shutil.which("clang++") or shutil.which("cmake")):
            raise unittest.SkipTest("nessun compilatore C++ disponibile")
        cls.tmp = tempfile.TemporaryDirectory()
        cls.binary = nb.build_native(Path(cls.tmp.name) / "build")
        if cls.binary is None:
            raise unittest.SkipTest("build nativa fallita (tollerato)")
        cls._env = mock.patch.dict(os.environ,
                                   {"VTOOL_NATIVE_BIN": str(cls.binary)})
        cls._env.start()

    @classmethod
    def tearDownClass(cls):
        if cls.binary is not None:
            cls._env.stop()
            cls.tmp.cleanup()

    def test_cpp_unit_tests(self):
        exe = Path(self.tmp.name) / "build" / "vtool_native_tests"
        if not exe.exists():
            self.skipTest("test C++ non buildati (build senza CMake)")
        proc = subprocess.run([str(exe)], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_native_matches_fallback(self):
        rng = random.Random(42)
        for w, h in [(9, 8), (64, 48), (37, 23), (16, 16)]:
            rows = [[rng.randrange(256) for _ in range(w)] for _ in range(h)]
            for size in (4, 8):
                self.assertEqual(nb.dhash(rows, hash_size=size),
                                 nb.dhash(rows, hash_size=size, **PY))
                self.assertEqual(nb.ahash(rows, hash_size=size),
                                 nb.ahash(rows, hash_size=size, **PY))
        vecs = [[rng.uniform(-1, 1) for _ in range(16)] for _ in range(50)]
        query = [rng.uniform(-1, 1) for _ in range(16)]
        native_top = nb.topk_cosine(query, vecs, k=5)
        python_top = nb.topk_cosine(query, vecs, k=5, **PY)
        self.assertEqual([i for i, _ in native_top],
                         [i for i, _ in python_top])
        for (_, s_nat), (_, s_py) in zip(native_top, python_top):
            self.assertAlmostEqual(s_nat, s_py, places=12)
        hashes = [rng.getrandbits(64) for _ in range(30)]
        self.assertEqual(nb.nearest_hashes(hashes[0], hashes, k=5),
                         nb.nearest_hashes(hashes[0], hashes, k=5, **PY))
        self.assertEqual(nb.hamming(hashes[0], hashes[1]),
                         nb.hamming(hashes[0], hashes[1], **PY))
        self.assertAlmostEqual(nb.cosine(query, vecs[0]),
                               nb.cosine(query, vecs[0], **PY), places=12)

    def test_cli_protocol_and_error_recovery(self):
        requests = [
            {"op": "hamming", "a": "0xff", "b": "0xfe"},
            {"op": "bogus"},
            {"op": "cosine", "a": [1, 0], "b": [0, 1]},
        ]
        proc = subprocess.run(
            [str(self.binary)],
            input="\n".join(json.dumps(r) for r in requests),
            capture_output=True, text=True, timeout=30)
        replies = [json.loads(line) for line in proc.stdout.splitlines()]
        self.assertEqual(replies[0], {"distance": 1})
        self.assertIn("error", replies[1])
        self.assertEqual(replies[2], {"score": 0.0})


if __name__ == "__main__":
    unittest.main()
