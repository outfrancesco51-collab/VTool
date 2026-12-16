"""Test offline per vtool.enhance: solo PIL (+ fake OpenCV con numpy).

Nessuna rete, nessun modello scaricato: il ramo OpenCV/dnn_superres e'
provato con un fake iniettabile, il fallback PIL forzando
``prefer_opencv=False`` (deterministico anche dove cv2 e' installato).
"""
import io
import json
import os
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from vtool import enhance

try:
    from PIL import Image, ImageDraw, ImageFilter
    HAS_PIL = True
except ImportError:  # pragma: no cover
    HAS_PIL = False
try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:  # pragma: no cover
    HAS_NUMPY = False


def png_bytes(image):
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def small_scene(size=(80, 60)):
    """Scena piccola, sfocata e poco contrastata: il caso d'uso tipico."""
    img = Image.new("RGB", size, (110, 110, 110))
    draw = ImageDraw.Draw(img)
    draw.rectangle([10, 10, 40, 50], fill=(140, 120, 100))
    draw.ellipse([45, 15, 70, 45], fill=(90, 130, 150))
    return png_bytes(img.filter(ImageFilter.GaussianBlur(1.5)))


def noisy_gray(size=(64, 64), seed=1):
    rng = random.Random(seed)
    img = Image.new("L", size, 128)
    pixels = img.load()
    for y in range(size[1]):
        for x in range(size[0]):
            pixels[x, y] = rng.choice([0, 255, 128, 128])
    return png_bytes(img)


class _FakeSuperRes:
    def __init__(self):
        self.model_path = None
        self.model = None
        self.scale = None

    def readModel(self, path):
        self.model_path = path

    def setModel(self, model, scale):
        self.model, self.scale = model, scale

    def upsample(self, img):
        h, w = img.shape[:2]
        resized = Image.fromarray(img).resize(
            (w * self.scale, h * self.scale), Image.Resampling.BICUBIC)
        return np.asarray(resized)


class FakeCV2:
    """Minimo OpenCV finto: abbastanza per esercitare il ramo cv2."""

    __version__ = "fake-4.x"
    INTER_LANCZOS4 = 4
    INTER_CUBIC = 2
    NORM_MINMAX = 32
    COLOR_RGB2BGR = 4
    COLOR_BGR2RGB = 4
    COLOR_BGR2LAB = 44
    COLOR_LAB2BGR = 56

    def __init__(self):
        self.sr = _FakeSuperRes()
        self.dnn_superres = SimpleNamespace(
            DnnSuperResImpl_create=lambda: self.sr)

    def cvtColor(self, img, code):
        if code in (self.COLOR_RGB2BGR, self.COLOR_BGR2RGB) \
                and img.ndim == 3:
            return np.ascontiguousarray(img[:, :, ::-1])
        return img.copy()

    def split(self, img):
        return tuple(img[:, :, i] for i in range(img.shape[2]))

    def merge(self, channels):
        return np.stack(channels, axis=2)

    def createCLAHE(self, clipLimit=2.0, tileGridSize=(8, 8)):
        return SimpleNamespace(apply=lambda img: img.copy())

    def fastNlMeansDenoising(self, img, *args):
        return img.copy()

    def fastNlMeansDenoisingColored(self, img, *args):
        return img.copy()

    def normalize(self, img, dst, alpha, beta, norm_type):
        return img.copy()

    def resize(self, img, dsize, interpolation=None):
        return np.asarray(Image.fromarray(img).resize(
            dsize, Image.Resampling.BICUBIC))

    def GaussianBlur(self, img, ksize, sigmaX=0):
        blurred = Image.fromarray(img).filter(
            ImageFilter.GaussianBlur(max(0.1, sigmaX)))
        return np.asarray(blurred)

    def addWeighted(self, a, alpha, b, beta, gamma):
        out = a.astype(float) * alpha + b.astype(float) * beta + gamma
        return np.clip(np.round(out), 0, 255).astype(np.uint8)


def no_model_env():
    env = dict(os.environ)
    env.pop(enhance.MODEL_ENV_VAR, None)
    return mock.patch.dict(os.environ, env, clear=True)


@unittest.skipUnless(HAS_PIL, "Pillow assente")
class TestMetricsAndNeeds(unittest.TestCase):
    def test_flat_vs_checkerboard_metrics(self):
        flat = enhance.image_metrics(
            png_bytes(Image.new("RGB", (64, 64), (128, 128, 128))))
        board = Image.new("L", (64, 64))
        pixels = board.load()
        for y in range(64):
            for x in range(64):
                pixels[x, y] = 255 if (x // 8 + y // 8) % 2 else 0
        sharp = enhance.image_metrics(png_bytes(board))
        self.assertEqual(flat["sharpness_laplacian_var"], 0.0)
        self.assertEqual(flat["contrast"], 0.0)
        self.assertGreater(sharp["sharpness_laplacian_var"], 1000)
        self.assertGreater(sharp["contrast"], flat["contrast"])
        self.assertEqual(sharp["dynamic_range_p95_p5"], 255)
        for key in ("width", "height", "brightness", "noise_proxy",
                    "gradient_mean", "entropy_bits", "saturation"):
            self.assertIn(key, sharp)

    def test_needs_enhancement_reasons_and_scale(self):
        verdict = enhance.needs_enhancement(small_scene())
        self.assertTrue(verdict["needed"])
        self.assertTrue(any("piccola" in r for r in verdict["reasons"]))
        self.assertGreaterEqual(verdict["suggested_scale"], 2.0)
        self.assertIn("non crea dettaglio reale", verdict["honesty"])
        big = Image.new("RGB", (800, 600), (200, 30, 30))
        ImageDraw.Draw(big).rectangle([100, 100, 700, 500],
                                      fill=(20, 20, 200))
        verdict = enhance.needs_enhancement(png_bytes(big))
        self.assertFalse(any("piccola" in r for r in verdict["reasons"]))

    def test_available_and_model_info(self):
        status = enhance.available()
        self.assertTrue(status["pil"])
        self.assertIn("opencv", status)
        self.assertIsNone(status["opencv_dnn_superres"])  # lazy, no import
        self.assertEqual(
            enhance.superres_model_info("/models/EDSR_x2.pb"),
            {"model": "edsr", "scale": 2, "path": "/models/EDSR_x2.pb"})
        self.assertEqual(
            enhance.superres_model_info("FSRCNN_x3.pb")["scale"], 3)
        self.assertIsNone(enhance.superres_model_info("modello.pb"))
        self.assertIsNone(enhance.superres_model_info(None))


@unittest.skipUnless(HAS_PIL, "Pillow assente")
class TestPilPipeline(unittest.TestCase):
    def test_upscale_png_report_and_honesty(self):
        result = enhance.enhance_image(small_scene(), scale=2,
                                       prefer_opencv=False)
        png, report = result                      # unpackabile
        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertEqual((result.width, result.height), (160, 120))
        self.assertEqual(report["engine"], "pillow")
        self.assertFalse(report["engine_detail"]["dnn_superres_used"])
        self.assertEqual(report["scale_effective"], 2.0)
        self.assertIn("non crea dettaglio reale", report["honesty"])
        steps = {s["name"]: s for s in report["steps"]}
        self.assertTrue(steps["upscale"]["applied"])
        self.assertIn("lanczos", steps["upscale"]["detail"])
        # Scena poco contrastata/sfocata: auto applica contrasto+sharpen,
        # salta il denoise (rumore basso) dichiarando il perche'.
        self.assertTrue(steps["contrast"]["applied"])
        self.assertIn("CLAHE non esiste in PIL",
                      steps["contrast"]["detail"])
        self.assertTrue(steps["sharpen"]["applied"])
        self.assertFalse(steps["denoise"]["applied"])
        metrics = report["metrics"]
        self.assertEqual(metrics["before"]["width"], 80)
        self.assertEqual(metrics["after"]["width"], 160)
        self.assertEqual(metrics["comparable_after"]["width"], 80)
        self.assertGreater(metrics["comparable_delta"]["contrast"], 0)
        self.assertGreater(
            metrics["comparable_delta"]["sharpness_laplacian_var"], 0)
        json.dumps(report)                        # report serializzabile
        json.dumps(result.to_dict())

    def test_denoise_reduces_noise_proxy(self):
        result = enhance.enhance_image(
            noisy_gray(), scale=1, auto=False, denoise_strength=0.8,
            sharpen_amount=0, contrast_strength=0, prefer_opencv=False)
        metrics = result.report["metrics"]
        self.assertGreater(metrics["before"]["noise_proxy"], 100)
        self.assertLess(metrics["comparable_after"]["noise_proxy"],
                        metrics["before"]["noise_proxy"] / 2)
        self.assertEqual((result.width, result.height), (64, 64))

    def test_contrast_and_sharpen_only(self):
        contrast = enhance.enhance_image(
            small_scene(), scale=1, auto=False, denoise_strength=0,
            sharpen_amount=0, contrast_strength=1.0,
            prefer_opencv=False)
        delta = contrast.report["metrics"]["comparable_delta"]
        self.assertGreater(delta["contrast"], 0.05)
        self.assertGreater(delta["dynamic_range_p95_p5"], 50)
        sharpen = enhance.enhance_image(
            small_scene(), scale=1, auto=False, denoise_strength=0,
            sharpen_amount=1.0, contrast_strength=0,
            prefer_opencv=False)
        self.assertGreater(
            sharpen.report["metrics"]["comparable_delta"]
            ["sharpness_laplacian_var"], 0)

    def test_scale_and_output_caps_declared(self):
        capped = enhance.enhance_image(
            png_bytes(Image.new("RGB", (40, 30), (10, 20, 30))),
            scale=10, prefer_opencv=False)
        self.assertEqual((capped.width, capped.height), (160, 120))  # 4x
        self.assertTrue(any("cappato a 4x" in w
                            for w in capped.report["warnings"]))
        capped = enhance.enhance_image(
            small_scene(), scale=4, max_output_dimension=100,
            prefer_opencv=False)
        self.assertLessEqual(max(capped.width, capped.height), 100)
        self.assertTrue(any("uscita cappata" in w
                            for w in capped.report["warnings"]))

    def test_target_size_alpha_grayscale_and_path(self):
        target = enhance.enhance_image(small_scene(), target_width=200,
                                       prefer_opencv=False)
        self.assertEqual((target.width, target.height), (200, 150))
        rgba = Image.new("RGBA", (30, 20), (255, 0, 0, 128))
        result = enhance.enhance_image(png_bytes(rgba), scale=2,
                                       prefer_opencv=False)
        out = Image.open(io.BytesIO(result.png_bytes))
        self.assertEqual(out.mode, "RGBA")
        self.assertAlmostEqual(out.getpixel((10, 10))[3], 128, delta=2)
        gray = enhance.enhance_image(noisy_gray(), scale=2,
                                     prefer_opencv=False)
        self.assertEqual(Image.open(io.BytesIO(gray.png_bytes)).mode, "L")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "frame.png"
            path.write_bytes(small_scene())
            from_path = enhance.enhance_image(path, prefer_opencv=False)
            self.assertEqual(from_path.report["input"]["filename"],
                             "frame.png")
            self.assertEqual(from_path.width, 160)

    def test_invalid_inputs_and_options(self):
        cases = [(b"", "empty"), (b"not an image", "decode_failed")]
        for data, code in cases:
            with self.subTest(code=code):
                with self.assertRaises(enhance.EnhanceError) as ctx:
                    enhance.enhance_image(data, prefer_opencv=False)
                self.assertEqual(ctx.exception.code, code)
        for kwargs in ({"scale": 0}, {"interpolation": "nearest"},
                       {"target_width": 0}, {"sconosciuta": 1}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(enhance.EnhanceError) as ctx:
                    enhance.enhance_image(small_scene(),
                                          prefer_opencv=False, **kwargs)
                self.assertEqual(ctx.exception.code, "invalid_option")
        with self.assertRaises(enhance.EnhanceError) as ctx:
            enhance.enhance_image("/non/esiste/frame.png")
        self.assertEqual(ctx.exception.code, "not_found")

    def test_default_engine_is_declared(self):
        # Con o senza cv2 installato: PNG valido e motore dichiarato.
        with no_model_env():
            result = enhance.enhance_image(small_scene(), scale=2)
        self.assertIn(result.report["engine"], ("pillow", "opencv"))
        self.assertEqual((result.width, result.height), (160, 120))
        if result.report["engine"] == "pillow":
            self.assertTrue(any("OpenCV" in w
                                for w in result.report["warnings"]))


@unittest.skipUnless(HAS_PIL and HAS_NUMPY, "Pillow/numpy assenti")
class TestOpenCVBranch(unittest.TestCase):
    def test_dnn_superres_when_model_present(self):
        fake = FakeCV2()
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "EDSR_x2.pb"
            model.write_bytes(b"fake weights, mai scaricati")
            result = enhance.enhance_image(
                small_scene(), scale=2, auto=False, cv2_module=fake,
                model_path=str(model))
        self.assertEqual(result.report["engine"], "opencv")
        self.assertTrue(result.report["engine_detail"]
                        ["dnn_superres_used"])
        self.assertEqual(result.report["engine_detail"]["model"]["model"],
                         "edsr")
        self.assertEqual((fake.sr.model, fake.sr.scale), ("edsr", 2))
        self.assertEqual((result.width, result.height), (160, 120))
        steps = {s["name"]: s for s in result.report["steps"]}
        self.assertIn("dnn_superres", steps["upscale"]["detail"])
        self.assertIn("CLAHE", steps["contrast"]["detail"])
        self.assertIn("fastNlMeans", steps["denoise"]["detail"])
        self.assertIn("unsharp", steps["sharpen"]["detail"])

    def test_resize_fallback_without_model(self):
        with no_model_env():
            result = enhance.enhance_image(
                small_scene(), scale=2, interpolation="cubic",
                cv2_module=FakeCV2())
        self.assertEqual(result.report["engine"], "opencv")
        self.assertFalse(result.report["engine_detail"]
                         ["dnn_superres_used"])
        steps = {s["name"]: s for s in result.report["steps"]}
        self.assertIn("INTER_CUBIC", steps["upscale"]["detail"])

    def test_missing_model_warns_or_raises_if_strict(self):
        with no_model_env():
            result = enhance.enhance_image(
                small_scene(), scale=2, cv2_module=FakeCV2(),
                model_path="/modelli/EDSR_x2.pb")
            self.assertFalse(result.report["engine_detail"]
                             ["dnn_superres_used"])
            self.assertTrue(any("non trovato" in w
                                for w in result.report["warnings"]))
            with self.assertRaises(enhance.EnhanceError) as ctx:
                enhance.enhance_image(
                    small_scene(), scale=2, cv2_module=FakeCV2(),
                    model_path="/modelli/EDSR_x2.pb", strict_model=True)
            self.assertEqual(ctx.exception.code, "model_unavailable")

    def test_opencv_failure_falls_back_to_pil(self):
        class BrokenCV2(FakeCV2):
            def cvtColor(self, img, code):
                raise RuntimeError("boom")

        result = enhance.enhance_image(small_scene(), scale=2,
                                       cv2_module=BrokenCV2())
        self.assertEqual(result.report["engine"], "pillow")
        self.assertTrue(any("fallback PIL" in w
                            for w in result.report["warnings"]))
        self.assertEqual((result.width, result.height), (160, 120))


@unittest.skipUnless(HAS_PIL, "Pillow assente")
class TestIntegration(unittest.TestCase):
    def test_prepare_for_analysis_scales_to_min_dimension(self):
        result = enhance.prepare_for_analysis(
            small_scene(), min_dimension=320, prefer_opencv=False)
        self.assertEqual((result.width, result.height), (320, 240))
        big = png_bytes(Image.new("RGB", (800, 600), (30, 100, 220)))
        result = enhance.prepare_for_analysis(
            big, min_dimension=640, prefer_opencv=False)
        self.assertEqual((result.width, result.height), (800, 600))
        self.assertEqual(result.report["scale_effective"], 1.0)

    def test_enhance_before_lens(self):
        blue = png_bytes(Image.new("RGB", (60, 40), (30, 100, 220)))
        out = enhance.enhance_before_lens(
            blue, enhance_kwargs={"scale": 2, "prefer_opencv": False})
        self.assertEqual(out["analysis"]["width"], 120)   # gia' migliorata
        self.assertEqual(out["analysis"]["colors"][0]["name_it"], "blu")
        self.assertEqual(out["enhance_report"]["engine"], "pillow")
        self.assertTrue(out["png_bytes"].startswith(b"\x89PNG"))

    def test_enhance_before_frame_search(self):
        out = enhance.enhance_before_frame_search(
            small_scene(),
            enhance_kwargs={"scale": 2, "prefer_opencv": False},
            ocr_engine=lambda data: "Trattoria Da Luigi Napoli",
            use_vision_model=False)
        self.assertEqual(out["features"]["width"], 160)
        self.assertIn("Trattoria", out["features"]["text"])
        self.assertTrue(out["features"]["queries"])
        self.assertIn("non crea dettaglio reale",
                      out["enhance_report"]["honesty"])


if __name__ == "__main__":
    unittest.main()
