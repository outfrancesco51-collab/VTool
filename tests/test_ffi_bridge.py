"""Test ponte FFI ctypes (vtool.native_bridge): passa anche senza lib.

Se la libreria condivisa vtool_ffi e' compilata (native/build/), i test
verificano anche il percorso nativo vero: versione, frame demo, FX
in-place, info header PSD. Senza libreria verificano il fallback pulito
(None/False, mai eccezioni per assenza del binario).
"""
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vtool import native_bridge as nb


def _psd_header(width=4, height=3, channels=3, depth=8, mode=3):
    return (b"8BPS" + (1).to_bytes(2, "big") + b"\x00" * 6
            + channels.to_bytes(2, "big") + height.to_bytes(4, "big")
            + width.to_bytes(4, "big") + depth.to_bytes(2, "big")
            + mode.to_bytes(2, "big"))


class TestFfiFallback(unittest.TestCase):
    def test_assenza_libreria_fallback_pulito(self):
        with mock.patch.dict(os.environ,
                             {"VTOOL_FFI_LIB": "/nonexistent/libvtool_ffi.so"}):
            nb._ffi_lib, nb._ffi_tried = None, False
            try:
                # find_ffi_library puo' comunque trovare una lib di sistema
                # o in native/build: in quel caso il percorso nativo e'
                # legittimo e i test nativi sotto lo coprono.
                if nb.find_ffi_library() is None:
                    self.assertFalse(nb.ffi_available())
                    self.assertIsNone(nb.ffi_version())
                    self.assertIsNone(nb.ffi_composite_demo(16, 9))
                    buf = bytearray(16 * 9 * 4)
                    self.assertFalse(nb.ffi_fx_apply(buf, 16, 9, "invert"))
                    self.assertIsNone(nb.ffi_psd_info(_psd_header()))
            finally:
                nb._ffi_lib, nb._ffi_tried = None, False

    def test_validazione_argomenti(self):
        with self.assertRaises(ValueError):
            nb.ffi_composite_demo(0, 9)
        with self.assertRaises(ValueError):
            nb.ffi_fx_apply(bytearray(10), 16, 9, "invert")


@unittest.skipUnless(nb.ffi_available(),
                     "libreria vtool_ffi non compilata: solo fallback")
class TestFfiNative(unittest.TestCase):
    def test_versione(self):
        self.assertEqual(nb.ffi_version(), "6.5.1.0")

    def test_composite_demo_frame(self):
        frame = nb.ffi_composite_demo(64, 36, 1.2)
        self.assertIsNotNone(frame)
        self.assertEqual(len(frame), 64 * 36 * 4)
        self.assertTrue(any(frame))  # non tutto nero/trasparente

    def test_fx_invert_e_sconosciuto(self):
        buf = bytearray([10, 20, 30, 255] * 4)
        self.assertTrue(nb.ffi_fx_apply(buf, 2, 2, "invert"))
        self.assertEqual(list(buf[:4]), [245, 235, 225, 255])
        self.assertFalse(nb.ffi_fx_apply(buf, 2, 2, "effetto-inesistente"))

    def test_psd_info_header(self):
        info = nb.ffi_psd_info(_psd_header(width=800, height=600))
        self.assertIsNotNone(info)
        self.assertEqual(info["width"], 800)
        self.assertEqual(info["height"], 600)
        self.assertEqual(info["channels"], 3)
        self.assertIsNone(nb.ffi_psd_info(b"non un psd"))


if __name__ == "__main__":
    unittest.main()
