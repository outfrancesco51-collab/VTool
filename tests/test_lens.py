"""Test offline per vtool.lens: immagini generate con PIL o byte minimi.

Nessuna rete, nessun OpenCV/pytesseract richiesti: detector, face
detector, OCR e search_fn sono iniettati come fake deterministici.
"""
import io
import struct
import unittest

from vtool import lens

try:
    from PIL import Image, ImageDraw
    HAS_PIL = True
except ImportError:  # pragma: no cover
    HAS_PIL = False


def make_png(size=(120, 80), color=(30, 100, 220), draw=None):
    img = Image.new("RGB", size, color)
    if draw:
        draw(ImageDraw.Draw(img), size)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def minimal_png_header(width=640, height=480):
    """Byte minimi: firma PNG + IHDR con dimensioni (fallback stdlib)."""
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR"
            + ihdr + b"\x00\x00\x00\x00")


class TestValidationAndHeaders(unittest.TestCase):
    def test_sniff_and_header_dimensions_minimal_bytes(self):
        data = minimal_png_header(640, 480)
        self.assertEqual(lens.sniff_format(data), "png")
        self.assertEqual(lens.header_dimensions(data), (640, 480))
        self.assertEqual(lens.sniff_format(b"GIF89a" + b"\x00" * 4), "gif")
        self.assertEqual(lens.sniff_format(b"not an image"), "unknown")

    def test_validate_upload_ok_and_extension_mismatch(self):
        info = lens.validate_upload(minimal_png_header(), "foto.jpg")
        self.assertTrue(info["ok"])
        self.assertEqual(info["format"], "png")  # decidono i magic bytes
        self.assertTrue(info["extension_mismatch"])

    def test_validate_upload_rejects(self):
        cases = [
            (b"", "empty"),
            (b"x" * 100, "unsupported_format"),
            (minimal_png_header(9000, 10), "dimension_too_large"),
            (minimal_png_header(8000, 8000), "too_many_pixels"),
        ]
        for data, code in cases:
            with self.subTest(code=code):
                with self.assertRaises(lens.LensError) as ctx:
                    lens.validate_upload(data)
                self.assertEqual(ctx.exception.code, code)

    def test_validate_upload_byte_limit(self):
        limits = lens.UploadLimits(max_bytes=10)
        with self.assertRaises(lens.LensError) as ctx:
            lens.validate_upload(minimal_png_header(), limits=limits)
        self.assertEqual(ctx.exception.code, "too_large")

    def test_available_declares_privacy(self):
        status = lens.available()
        self.assertIn("pil", status)
        self.assertIn("Nessuna identificazione", status["privacy"])


@unittest.skipUnless(HAS_PIL, "Pillow assente")
class TestAnalysis(unittest.TestCase):
    def test_blue_image_analysis(self):
        result = lens.analyze_image(make_png(color=(30, 100, 220)))
        self.assertTrue(result["available"])
        self.assertEqual((result["width"], result["height"]), (120, 80))
        self.assertEqual(result["orientation"], "orizzontale")
        self.assertEqual(result["colors"][0]["name_it"], "blu")
        self.assertGreater(result["colors"][0]["fraction"], 0.9)
        self.assertEqual(len(result["phash"]["dhash"]), 16)
        self.assertEqual(len(result["histogram"]), 16)
        self.assertEqual(len(result["grid_3x3"]), 3)
        self.assertIn("blu", result["summary"])
        scene_tags = [t["tag"] for t in result["scene"]["tags"]]
        self.assertIn("cielo o acqua", scene_tags)

    def test_green_and_white_document_scene(self):
        green = lens.analyze_image(make_png(color=(20, 160, 40)))
        self.assertIn("vegetazione/natura",
                      [t["tag"] for t in green["scene"]["tags"]])
        doc = lens.analyze_image(make_png(
            color=(250, 250, 250),
            draw=lambda d, s: [d.line([(10, y), (110, y)],
                                      fill=(20, 20, 20))
                               for y in range(15, 75, 10)]))
        self.assertIn("documento o sfondo chiaro",
                      [t["tag"] for t in doc["scene"]["tags"]])
        self.assertGreater(doc["edge_density"], 0)

    def test_color_names(self):
        self.assertEqual(lens.color_name((255, 0, 0)), ("rosso", "red"))
        self.assertEqual(lens.color_name((255, 255, 255))[0], "bianco")
        self.assertEqual(lens.color_name((0, 0, 0))[0], "nero")
        self.assertEqual(lens.color_name((128, 128, 128))[0], "grigio")

    def test_detector_objects_and_identity_stripped(self):
        def detector(data):
            return [
                {"label": "car", "confidence": 0.9, "name": "Mario Rossi",
                 "person_id": 42, "embedding": [0.1, 0.2],
                 "x": 0.1, "y": 0.2, "w": 0.4, "h": 0.3},
                {"label": "person", "confidence": 1.7,
                 "bbox": [0.6, 0.1, 0.8, 0.9]},
                {"confidence": 0.5},  # senza label: scartata
            ]
        result = lens.analyze_image(make_png(), detector=detector)
        self.assertEqual([o["label"] for o in result["objects"]],
                         ["person", "car"])  # ordinate per confidenza
        car = result["objects"][1]
        self.assertNotIn("name", car)
        self.assertNotIn("embedding", str(result["objects"]))
        self.assertEqual(result["objects"][0]["confidence"], 1.0)
        self.assertAlmostEqual(result["objects"][0]["box"]["w"], 0.2)

    def test_face_presence_only_never_identity(self):
        def faces(data):
            return [{"x": 0.3, "y": 0.2, "w": 0.2, "h": 0.25,
                     "name": "Persona Nota", "age": 30}]
        result = lens.analyze_image(make_png(), face_detector=faces)
        self.assertEqual(result["face_count"], 1)
        self.assertEqual(result["faces"][0]["label"], "face")
        self.assertTrue(result["faces"][0]["presence_only"])
        self.assertNotIn("Persona Nota", str(result))
        self.assertIn("nessuna identificazione", result["summary"])

    def test_ocr_injected_and_unavailable(self):
        data = make_png(color=(255, 255, 255))
        result = lens.analyze_image(
            data, ocr=True,
            ocr_engine=lambda b: "Trattoria Da Luigi Napoli menu")
        self.assertTrue(result["ocr"]["available"])
        self.assertIn("Trattoria", result["ocr"]["text"])
        self.assertIn("testo/documento",
                      [t["tag"] for t in result["scene"]["tags"]])
        # Senza motore: pytesseract assente o presente, mai eccezione.
        plain = lens.extract_text(data)
        self.assertIn("available", plain)
        if not plain["available"]:
            self.assertEqual(plain["text"], "")
        not_run = lens.analyze_image(data)
        self.assertFalse(not_run["ocr"]["requested"])

    def test_perceptual_hash_and_compare(self):
        def scene(d, s):
            d.rectangle([0, 0, 60, 80], fill=(255, 255, 255))
            d.ellipse([70, 20, 110, 60], fill=(255, 200, 0))
        original = make_png(color=(0, 0, 0), draw=scene)
        same = lens.compare_images(original, original)
        self.assertTrue(same["same_file"])
        self.assertEqual(same["dhash_distance"], 0)
        self.assertEqual(same["hash_similarity"], 1.0)
        # Resize: quasi-duplicato, distanza piccola.
        img = Image.open(io.BytesIO(original)).resize((60, 40))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        resized = lens.compare_images(original, buf.getvalue())
        self.assertLessEqual(resized["dhash_distance"], 6)
        self.assertIn("quasi-duplicato", resized["verdict"])
        # Gradiente orizzontale inverso: dHash quasi opposto.
        inverse = make_png(
            color=(0, 0, 0),
            draw=lambda d, s: [d.line([(x, 0), (x, 80)],
                                      fill=(255 - x * 2,) * 3)
                               for x in range(120)])
        different = lens.compare_images(original, inverse)
        self.assertGreater(different["dhash_distance"], 14)
        self.assertIsNone(lens.hamming_distance("zz", "00"))
        self.assertIsNone(lens.hash_similarity("abcd", "ab"))

    def test_decode_failure_raises_lens_error(self):
        broken = minimal_png_header()  # header ok, pixel assenti
        with self.assertRaises(lens.LensError) as ctx:
            lens.analyze_image(broken)
        self.assertEqual(ctx.exception.code, "decode_failed")


@unittest.skipUnless(HAS_PIL, "Pillow assente")
class TestSearchByImage(unittest.TestCase):
    def _analysis(self):
        return lens.analyze_image(
            make_png(color=(200, 30, 30)),
            ocr=True, ocr_engine=lambda b: "Fiat Panda rossa Napoli",
            detector=lambda b: [{"label": "car", "confidence": 0.95,
                                 "x": 0.2, "y": 0.3, "w": 0.5, "h": 0.4}])

    def test_build_search_queries(self):
        queries = lens.build_search_queries(self._analysis())
        texts = [q["query"] for q in queries]
        kinds = [q["kind"] for q in queries]
        self.assertIn("car", texts)
        self.assertIn("ocr", kinds)
        self.assertIn("red car", texts)
        self.assertEqual(len(texts), len(set(texts)))  # deduplicate

    def test_search_ranks_hash_and_text(self):
        analysis = self._analysis()
        twin = make_png(color=(200, 30, 30))  # stessi byte dell'originale
        candidates = [
            {"title": "Montagna innevata", "url": "https://x.test/1",
             "tags": ["snow"]},
            {"title": "Red car Fiat Panda Napoli",
             "url": "https://x.test/2", "tags": ["car"],
             "data": twin},
            {"title": "Red car Fiat Panda Napoli",
             "url": "https://x.test/2", "tags": ["car"]},  # duplicato URL
        ]
        out = lens.search_by_image(None, candidates=candidates,
                                   analysis=analysis)
        self.assertEqual(len(out["results"]), 2)  # dedupe per URL
        top = out["results"][0]
        self.assertEqual(top["url"], "https://x.test/2")
        self.assertEqual(top["hash_distance"], 0)
        self.assertTrue(top["near_duplicate"])
        self.assertGreater(top["score"], out["results"][1]["score"])
        self.assertIn("hash", top["components"])

    def test_search_fn_injected_offline(self):
        calls = []

        def search_fn(query):
            calls.append(query)
            return [{"title": f"risultato {query}",
                     "url": f"https://x.test/{len(calls)}"}]

        out = lens.search_by_image(None, search_fn=search_fn,
                                   analysis=self._analysis())
        self.assertTrue(calls)
        self.assertTrue(out["results"])
        self.assertEqual(out["errors"], {})


@unittest.skipUnless(HAS_PIL, "Pillow assente")
class TestChat(unittest.TestCase):
    def setUp(self):
        self.session = lens.LensSession(
            make_png(color=(30, 100, 220)),
            ocr=True, ocr_engine=lambda b: "Benvenuti a Napoli",
            detector=lambda b: [{"label": "boat", "confidence": 0.8,
                                 "x": 0.05, "y": 0.7, "w": 0.3, "h": 0.2}],
            face_detector=lambda b: [{"x": 0.4, "y": 0.3,
                                      "w": 0.15, "h": 0.2}])

    def test_chat_intents(self):
        cases = [
            ("Descrivi l'immagine", "describe", "120x80"),
            ("Che colori ci sono?", "colors", "blu"),
            ("Che testo c'è scritto?", "ocr", "Napoli"),
            ("Che oggetti ci sono?", "objects", "boat"),
            ("Quanti volti ci sono?", "faces", "1"),
            ("Che scena è?", "scene", "euristica"),
            ("È nitida? Che qualità ha?", "quality", "luminosità"),
            ("Che dimensioni e formato ha?", "dimensions", "PNG"),
            ("Cerca immagini simili", "search", "boat"),
            ("Che hash ha? È un duplicato?", "hash", "dHash"),
            ("Cosa c'è in alto a sinistra?", "position", "blu"),
        ]
        for question, intent, needle in cases:
            with self.subTest(question=question):
                reply = self.session.ask(question)
                self.assertEqual(reply["intent"], intent)
                self.assertIn(needle, reply["answer"])
        self.assertEqual(len(self.session.history), len(cases))

    def test_chat_refuses_identification(self):
        reply = self.session.ask("Chi è la persona nella foto?")
        self.assertEqual(reply["intent"], "privacy_identity")
        self.assertIn("Non identifico", reply["answer"])

    def test_chat_honest_when_ocr_not_run(self):
        analysis = lens.analyze_image(make_png())
        reply = lens.chat_about_image(analysis, "Leggi il testo")
        self.assertIn("non è stato eseguito", reply["answer"])

    def test_chat_fallback_and_empty(self):
        self.assertEqual(self.session.ask("")["intent"], "help")
        reply = self.session.ask("Qual è il senso della vita?")
        self.assertEqual(reply["intent"], "fallback")
        self.assertTrue(reply["suggestions"])


if __name__ == "__main__":
    unittest.main()
