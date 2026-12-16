"""Test offline per vtool.frame_search: mock search, nessun download.

Nessuna rete: search_fn, detector, OCR, modello vision, loader e
thumbnail_fetcher sono fake iniettati. Le immagini sono generate con
Pillow (se assente, i test che la richiedono vengono saltati).
"""
import io
import os
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from vtool import frame_search as fs

try:
    from PIL import Image, ImageDraw
    HAS_PIL = True
except ImportError:  # pragma: no cover
    HAS_PIL = False

OCR_TEXT = "Fiat Panda rossa Napoli"


def make_png(size=(160, 90), color=(200, 30, 30), draw=None):
    img = Image.new("RGB", size, color)
    if draw:
        draw(ImageDraw.Draw(img), size)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def frame_kwargs(**overrides):
    kwargs = {
        "ocr_engine": lambda data: OCR_TEXT,
        "detector": lambda data: [{"label": "car", "confidence": 0.95,
                                   "x": 0.2, "y": 0.3, "w": 0.5,
                                   "h": 0.4}],
        "env": {},  # nessun modello vision configurato di default
    }
    kwargs.update(overrides)
    return kwargs


def mock_search(calls=None):
    """Provider finto: stesso catalogo per ogni query, come una API."""
    catalog = [
        {"title": "Montagna innevata in inverno",
         "url": "https://example.test/montagna", "channel": "Natura HD",
         "platform": "youtube", "description": "neve e trekking"},
        {"title": "Fiat Panda rossa a Napoli: giro in citta",
         "url": "https://example.test/panda", "channel": "Canale Auto",
         "channel_url": "https://example.test/@canaleauto",
         "platform": "youtube",
         "description": "car test drive Napoli"},
        {"title": "Ricetta pizza napoletana",
         "url": "https://example.test/pizza", "channel": "Cucina Vera",
         "platform": "dailymotion", "description": "impasto e forno"},
    ]

    def search_fn(query, limit):
        if calls is not None:
            calls.append((query, limit))
        return catalog

    return search_fn


@unittest.skipUnless(HAS_PIL, "Pillow assente")
class TestExtractFeatures(unittest.TestCase):
    def test_extracts_text_objects_scene_colors_hash(self):
        features = fs.extract_frame_features(make_png(), **frame_kwargs())
        self.assertTrue(features["lens_used"])
        self.assertEqual(features["text"], OCR_TEXT)
        self.assertEqual([o["label"] for o in features["objects"]], ["car"])
        self.assertEqual(features["colors"][0]["name_it"], "rosso")
        self.assertEqual(len(features["phash"]["dhash"]), 16)
        self.assertEqual(len(features["sha256"]), 64)
        self.assertIn("label", features["scene"])
        self.assertIn("car", features["summary"])
        # Nessun modello vision configurato: dichiarato, non simulato.
        self.assertFalse(features["vision_model"]["used"])
        self.assertIn("VTOOL_VISION_MODEL",
                      features["vision_model"]["note"])

    def test_path_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "frame.png"
            path.write_bytes(make_png())
            features = fs.extract_frame_features(str(path),
                                                 **frame_kwargs())
        self.assertEqual(features["filename"], "frame.png")
        self.assertEqual((features["width"], features["height"]), (160, 90))

    def test_invalid_uploads_raise_with_code(self):
        cases = [(b"", "empty"), (b"non un frame", "unsupported_format")]
        for data, code in cases:
            with self.subTest(code=code):
                with self.assertRaises(fs.FrameSearchError) as ctx:
                    fs.extract_frame_features(data, env={})
                self.assertEqual(ctx.exception.code, code)
        with self.assertRaises(fs.FrameSearchError) as ctx:
            fs.extract_frame_features(make_png(), max_bytes=10, env={})
        self.assertEqual(ctx.exception.code, "too_large")
        with self.assertRaises(fs.FrameSearchError) as ctx:
            fs.extract_frame_features("/non/esiste/frame.png", env={})
        self.assertEqual(ctx.exception.code, "not_found")

    def test_fallback_without_lens(self):
        with mock.patch.object(fs, "_load_lens", return_value=None):
            features = fs.extract_frame_features(make_png(),
                                                 **frame_kwargs())
        self.assertFalse(features["lens_used"])
        self.assertEqual(features["format"], "png")
        self.assertEqual(features["text"], OCR_TEXT)      # OCR iniettato
        self.assertEqual(features["objects"][0]["label"], "car")
        self.assertIsNone(features["phash"])              # dichiarato
        self.assertIn("fallback", features["note"])

    def test_no_person_identification_anywhere(self):
        def detector(data):
            return [{"label": "person", "confidence": 0.9,
                     "name": "Mario Rossi", "person_id": 7,
                     "embedding": [0.1, 0.2]}]

        def faces(data):
            return [{"x": 0.3, "y": 0.2, "w": 0.2, "h": 0.25,
                     "name": "Mario Rossi", "age": 40}]

        def vision(data, prompt):
            self.assertIn("NON identificare", prompt)
            return {"caption": "una persona vicino a un'auto rossa",
                    "text": "", "objects": ["car", "person"],
                    "scene": "strada", "keywords": ["auto rossa"],
                    "author": "Mario Rossi", "identity": "Mario Rossi"}

        features = fs.extract_frame_features(
            make_png(), **frame_kwargs(detector=detector,
                                       face_detector=faces,
                                       vision_model=vision))
        self.assertEqual(features["face_count"], 1)  # solo presenza
        self.assertNotIn("Mario Rossi", str(features))
        self.assertNotIn("embedding", str(features))
        self.assertIn("nessuna identificazione",
                      features["privacy"].lower())


@unittest.skipUnless(HAS_PIL, "Pillow assente")
class TestVisionModel(unittest.TestCase):
    def test_env_config_and_status_no_download(self):
        env = {"VTOOL_VISION_MODEL": "org/modello-vision-open"}
        config = fs.VisionConfig.from_env(env)
        self.assertTrue(config.configured)
        self.assertFalse(config.allow_download)
        self.assertTrue(config.local_files_only)
        status = fs.vision_model_status(env)
        self.assertEqual(status["model_id"], "org/modello-vision-open")
        self.assertIn("nessun download automatico", status["note"])
        self.assertFalse(fs.VisionConfig.from_env({}).configured)

    def test_loader_is_lazy_and_local_only(self):
        calls = []

        def loader(config):
            calls.append(config)
            return lambda data, prompt: {
                "caption": "auto rossa in una strada di Napoli",
                "text": "Panda", "objects": [{"label": "car",
                                              "confidence": 0.8}],
                "scene": "strada urbana",
                "keywords": ["fiat panda", "napoli"]}

        env = {"VTOOL_VISION_MODEL": "org/modello-vision-open"}
        fs.vision_model_status(env)  # lo status non deve caricare nulla
        self.assertEqual(calls, [])
        fs.clear_vision_cache()
        try:
            features = fs.extract_frame_features(
                make_png(), **frame_kwargs(env=env, vision_loader=loader))
        finally:
            fs.clear_vision_cache()
        self.assertEqual(len(calls), 1)          # caricato una volta sola
        self.assertTrue(calls[0].local_files_only)
        self.assertFalse(calls[0].allow_download)
        self.assertTrue(features["vision_model"]["used"])
        self.assertEqual(features["vision_text"], "Panda")
        self.assertIn("fiat panda", features["keywords"])
        self.assertEqual(features["scene"]["vision_label"],
                         "strada urbana")
        # Oggetti lens+vision fusi, sorgenti tracciate.
        car = features["objects"][0]
        self.assertEqual(set(car["sources"]), {"lens", "vision"})

    def test_vision_disabled_and_failure_fall_back_honestly(self):
        def exploding_loader(config):
            raise OSError("modello assente in locale")

        env = {"VTOOL_VISION_MODEL": "org/non-scaricato"}
        features = fs.extract_frame_features(
            make_png(), **frame_kwargs(env=env,
                                       vision_loader=exploding_loader))
        self.assertFalse(features["vision_model"]["used"])
        self.assertIn("OSError", features["vision_model"]["error"])
        self.assertEqual(features["text"], OCR_TEXT)  # Lens continua

        calls = []
        features = fs.extract_frame_features(
            make_png(), **frame_kwargs(
                env=env, use_vision_model=False,
                vision_loader=lambda cfg: calls.append(cfg)))
        self.assertEqual(calls, [])  # disattivato: mai caricato
        self.assertIn("disattivato", features["vision_model"]["note"])

    def test_vision_plain_text_output_parsed_as_caption(self):
        features = fs.extract_frame_features(
            make_png(), **frame_kwargs(
                vision_model=lambda data, prompt:
                "Un'auto rossa parcheggiata a Napoli"))
        self.assertIn("Napoli", features["caption"])


@unittest.skipUnless(HAS_PIL, "Pillow assente")
class TestQueries(unittest.TestCase):
    def test_queries_from_evidence_weighted_and_deduped(self):
        features = fs.extract_frame_features(make_png(), **frame_kwargs())
        queries = features["queries"]
        texts = [q["query"] for q in queries]
        self.assertEqual(texts[0], "fiat panda rossa napoli")  # OCR prima
        self.assertIn("car", texts)
        self.assertIn("red car", texts)                        # colore+ogg.
        self.assertEqual(len(texts), len(set(texts)))
        weights = [q["weight"] for q in queries]
        self.assertEqual(weights, sorted(weights, reverse=True))
        self.assertTrue(all(q["reason"] for q in queries))

    def test_no_queries_without_evidence(self):
        features = {"text": "", "vision_text": "", "caption": "",
                    "keywords": [], "objects": [{"label": "person"}],
                    "scene": {"tags": []}, "colors": []}
        self.assertEqual(fs.build_frame_queries(features), [])


@unittest.skipUnless(HAS_PIL, "Pillow assente")
class TestSearchFrame(unittest.TestCase):
    def test_mock_search_finds_probable_video_and_author(self):
        calls = []
        out = fs.search_frame(make_png(), search_fn=mock_search(calls),
                              **frame_kwargs())
        self.assertTrue(calls)  # query derivate dal frame, non inventate
        self.assertIn("fiat panda rossa napoli", [q for q, _ in calls])
        top = out["candidates"][0]
        self.assertEqual(top["url"], "https://example.test/panda")
        self.assertIs(out["probable_video"], top)
        self.assertGreater(top["confidence"],
                           out["candidates"][1]["confidence"])
        self.assertLess(top["confidence"], 1.0)
        self.assertLessEqual(top["confidence"], fs.MAX_CONFIDENCE)
        self.assertTrue(any("testo OCR" in e for e in top["evidence"]))
        self.assertTrue(any("oggetti in comune" in e
                            for e in top["evidence"]))
        self.assertIn("mai 100%", top["explanation"])
        author = out["probable_author"]
        self.assertEqual(author["name"], "Canale Auto")
        self.assertLess(author["confidence"], 1.0)
        self.assertTrue(any("metadati" in e for e in author["evidence"]))
        self.assertIn("Canale Auto", out["summary"])

    def test_dedupe_across_queries_with_provenance(self):
        out = fs.search_frame(make_png(), search_fn=mock_search(),
                              **frame_kwargs())
        urls = [c["url"] for c in out["candidates"]]
        self.assertEqual(len(urls), len(set(urls)))
        top = out["candidates"][0]
        self.assertGreater(len(top["found_in_queries"]), 1)

    def test_perfect_evidence_still_never_100_percent(self):
        frame = make_png(draw=lambda d, s: d.rectangle(
            [0, 0, 80, 90], fill=(255, 255, 255)))

        def search_fn(query, limit):
            return [{"title": OCR_TEXT, "url": "https://example.test/x",
                     "channel": "Canale Auto", "platform": "youtube",
                     "description": "car red strada",
                     "thumbnail_bytes": frame}]  # thumbnail = frame

        def vision(data, prompt):
            return {"caption": "car rossa", "text": OCR_TEXT,
                    "objects": ["car"], "scene": "strada",
                    "keywords": ["fiat", "panda", "napoli"]}

        out = fs.search_frame(frame, search_fn=search_fn,
                              **frame_kwargs(vision_model=vision))
        top = out["candidates"][0]
        self.assertEqual(top["hash_distance"], 0)
        self.assertLess(top["confidence"], 1.0)
        self.assertLessEqual(top["confidence"], 0.97)
        self.assertGreater(top["confidence"], 0.80)
        self.assertEqual(top["verdict"], "molto probabile")
        self.assertTrue(any("hash percettivo" in e
                            for e in top["evidence"]))

    def test_weak_evidence_declares_no_probable_video(self):
        def search_fn(query, limit):
            return [{"title": "Video generico", "url": "https://x.test/1",
                     "channel": "Qualcuno", "description": "car"}]

        out = fs.search_frame(
            make_png(), search_fn=search_fn,
            **frame_kwargs(ocr_engine=lambda data: ""))
        self.assertIsNone(out["probable_video"])
        self.assertIsNone(out["probable_author"])
        self.assertLess(out["candidates"][0]["confidence"],
                        fs.PROBABLE_THRESHOLD)
        self.assertIn("Nessun video abbastanza probabile", out["summary"])

    def test_search_fn_protocols_and_errors(self):
        # Tupla (risultati, errori) stile providers.search_all.
        def tuple_search(query):
            return ([{"title": OCR_TEXT, "url": "https://x.test/1",
                      "channel": "Canale Auto"}], {"youtube": "timeout"})

        out = fs.search_frame(make_png(), search_fn=tuple_search,
                              **frame_kwargs())
        self.assertEqual(out["probable_video"]["channel"], "Canale Auto")
        self.assertTrue(any("timeout" in e for e in out["errors"].values()))

        # Una query che esplode non blocca le altre.
        def flaky(query, limit, sites):
            if "fiat" in query:
                raise RuntimeError("provider giu")
            return [{"title": OCR_TEXT, "url": "https://x.test/2",
                     "channel": "Canale Auto"}]

        out = fs.search_frame(make_png(), search_fn=flaky, **frame_kwargs())
        self.assertTrue(out["candidates"])
        self.assertTrue(any("provider giu" in e
                            for e in out["errors"].values()))

    def test_thumbnail_fetcher_adds_hash_evidence(self):
        frame = make_png(draw=lambda d, s: d.ellipse(
            [40, 15, 120, 75], fill=(255, 220, 0)))
        fetched = []

        def fetcher(url):
            fetched.append(url)
            return frame if url.endswith("panda.jpg") else make_png(
                color=(10, 10, 200))

        def search_fn(query, limit):
            return [
                {"title": OCR_TEXT, "url": "https://x.test/panda",
                 "channel": "Canale Auto",
                 "thumbnail": "https://x.test/panda.jpg"},
                {"title": OCR_TEXT, "url": "https://x.test/altro",
                 "channel": "Altro Canale",
                 "thumbnail": "https://x.test/altro.jpg"},
            ]

        out = fs.search_frame(frame, search_fn=search_fn,
                              thumbnail_fetcher=fetcher, **frame_kwargs())
        self.assertTrue(fetched)
        top = out["candidates"][0]
        self.assertEqual(top["url"], "https://x.test/panda")
        self.assertEqual(top["hash_distance"], 0)
        self.assertGreater(top["confidence"],
                           out["candidates"][1]["confidence"])

    def test_author_aggregation_supporting_videos(self):
        def search_fn(query, limit):
            return [
                {"title": OCR_TEXT, "url": "https://x.test/1",
                 "channel": "Canale Auto"},
                {"title": "Fiat Panda Napoli parte due",
                 "url": "https://x.test/2", "channel": "Canale Auto"},
                {"title": "Montagna", "url": "https://x.test/3",
                 "channel": "Natura HD"},
            ]

        out = fs.search_frame(make_png(), search_fn=search_fn,
                              **frame_kwargs())
        author = out["probable_author"]
        self.assertEqual(author["name"], "Canale Auto")
        self.assertEqual(len(author["supporting_videos"]), 2)
        self.assertLessEqual(author["confidence"], fs.MAX_CONFIDENCE)

    def test_default_backend_uses_providers(self):
        fake = mock.Mock(return_value=(
            [{"title": OCR_TEXT, "url": "https://x.test/1",
              "channel": "Canale Auto", "platform": "youtube"}], {}))
        with mock.patch("vtool.providers.search_all", fake):
            out = fs.search_frame(make_png(), search_backend="providers",
                                  **frame_kwargs())
        self.assertTrue(fake.called)
        self.assertEqual(out["probable_author"]["name"], "Canale Auto")

    def test_ambiguity_reduces_confidence(self):
        features = fs.extract_frame_features(make_png(), **frame_kwargs())
        twins = [
            {"title": OCR_TEXT, "url": "https://x.test/a",
             "channel": "Canale A", "description": "car"},
            {"title": OCR_TEXT, "url": "https://x.test/b",
             "channel": "Canale B", "description": "car"},
        ]
        ranked = fs.rank_candidates(features, twins)
        self.assertTrue(any("ambiguita" in e
                            for e in ranked[0]["evidence"]))
        single = fs.rank_candidates(features, twins[:1])
        self.assertLess(ranked[0]["confidence"],
                        single[0]["confidence"])

    def test_calibration_monotonic_and_capped(self):
        self.assertLess(fs._calibrate(0.2, 0.3), fs._calibrate(0.8, 0.3))
        self.assertLess(fs._calibrate(1.0, 0.4), fs._calibrate(1.0, 1.0))
        self.assertEqual(fs._calibrate(1.0, 1.0), fs.MAX_CONFIDENCE)
        self.assertLess(fs.MAX_CONFIDENCE, 1.0)
        self.assertEqual(fs._calibrate(0.0, 1.0), 0.0)


class TestWithoutPillow(unittest.TestCase):
    def test_available_and_header_fallback(self):
        status = fs.available(env={})
        self.assertIn("lens", status)
        self.assertFalse(status["vision_model"]["configured"])
        ihdr = struct.pack(">IIBBBBB", 640, 480, 8, 2, 0, 0, 0)
        header_only = (b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13)
                       + b"IHDR" + ihdr + b"\x00\x00\x00\x00")
        with mock.patch.object(fs, "_load_lens", return_value=None):
            features = fs.extract_frame_features(header_only, env={},
                                                 ocr=False)
        self.assertEqual((features["width"], features["height"]),
                         (640, 480))


if __name__ == "__main__":
    unittest.main()
