"""Test offline per vtool.video_analysis.

Nessuna rete, nessun OpenCV/ffmpeg reali richiesti: MP4 minimo
sintetico costruito box-per-box con la stdlib, estrattori/lens/
frame_search/search_fn iniettati come fake deterministici, OpenCV e
ffmpeg simulati con mock. Il modello locale e' solo un nome in env.
"""
import io
import struct
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from vtool import video_analysis as va

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:  # pragma: no cover
    HAS_PIL = False


# ----------------------------------------------------------------------
# MP4 minimo sintetico (box ISO-BMFF costruite a mano)
# ----------------------------------------------------------------------
def box(box_type: bytes, payload: bytes) -> bytes:
    return struct.pack(">I", 8 + len(payload)) + box_type + payload


def _mvhd(timescale=1000, duration=6000):
    payload = (b"\x00\x00\x00\x00"                      # version/flags
               + struct.pack(">IIII", 0, 0, timescale, duration)
               + b"\x00" * 80)
    return box(b"mvhd", payload)


def _tkhd(width=640, height=360, duration=6000, track_id=1):
    payload = (b"\x00\x00\x00\x07"                      # version/flags
               + struct.pack(">IIIII", 0, 0, track_id, 0, duration)
               + b"\x00" * 8 + b"\x00" * 8 + b"\x00" * 36
               + struct.pack(">II", width << 16, height << 16))
    return box(b"tkhd", payload)


def _mdhd(timescale=1000, duration=6000, language="ita"):
    packed = 0
    for char in language:
        packed = (packed << 5) | (ord(char) - 0x60)
    payload = (b"\x00\x00\x00\x00"
               + struct.pack(">IIII", 0, 0, timescale, duration)
               + struct.pack(">HH", packed, 0))
    return box(b"mdhd", payload)


def _hdlr(handler=b"vide"):
    return box(b"hdlr", b"\x00\x00\x00\x00" + b"\x00" * 4 + handler
               + b"\x00" * 12 + b"handler\x00")


def _stsd(codec=b"avc1", width=640, height=360):
    entry = (struct.pack(">I", 86) + codec + b"\x00" * 6
             + struct.pack(">H", 1) + b"\x00" * 16
             + struct.pack(">HH", width, height) + b"\x00" * 50)
    return box(b"stsd", b"\x00\x00\x00\x00" + struct.pack(">I", 1) + entry)


def _stbl(codec=b"avc1", width=640, height=360, samples=180):
    return box(b"stbl", b"".join([
        _stsd(codec, width, height),
        box(b"stsz", b"\x00" * 4 + struct.pack(">II", 0, samples)),
        box(b"stss", b"\x00" * 4 + struct.pack(">III", 2, 1, 90)),
        box(b"stts", b"\x00" * 4 + struct.pack(">III", 1, samples, 33)),
    ]))


def _trak(handler=b"vide", codec=b"avc1", width=640, height=360,
          track_id=1, samples=180):
    mdia = box(b"mdia", _mdhd() + _hdlr(handler)
               + box(b"minf", _stbl(codec, width, height, samples)))
    return box(b"trak", _tkhd(width, height, track_id=track_id) + mdia)


def make_mp4(faststart=True, with_audio=True):
    ftyp = box(b"ftyp", b"isom" + struct.pack(">I", 512)
               + b"isomiso2avc1mp41")
    tracks = _trak()
    if with_audio:
        tracks += _trak(b"soun", b"mp4a", 0, 0, track_id=2, samples=280)
    moov = box(b"moov", _mvhd() + tracks)
    mdat = box(b"mdat", b"\x00" * 64)
    return ftyp + (moov + mdat if faststart else mdat + moov)


def fake_frames():
    """Tre frame iniettati: due scene, hash percettivi espliciti."""
    return [
        {"data": b"FRAME-A", "timestamp_s": 0.0,
         "dhash": "0000000000000000"},
        {"data": b"FRAME-B", "timestamp_s": 2.0,
         "dhash": "ffffffffffffffff"},
        {"data": b"FRAME-C", "timestamp_s": 4.0,
         "dhash": "ffffffffffffff00"},
    ]


def fake_lens(data):
    """Analizzatore lens fake: oggetti/testo/scena + identita' da strip."""
    if data == b"FRAME-A":
        return {"available": True,
                "objects": [{"label": "car", "confidence": 0.9,
                             "name": "Mario Rossi", "person_id": 7,
                             "embedding": [0.1, 0.2]}],
                "faces": [{"label": "face", "name": "Persona Nota"}],
                "face_count": 1,
                "ocr": {"text": "Trattoria Napoli"},
                "scene": {"label": "strada/veicoli",
                          "tags": [{"tag": "strada/veicoli",
                                    "confidence": 0.8}]},
                "colors": [{"hex": "#c81e1e", "name_it": "rosso",
                            "name_en": "red", "fraction": 0.6}]}
    return {"available": True,
            "objects": [{"label": "car", "confidence": 0.7},
                        {"label": "boat", "confidence": 0.6}],
            "face_count": 0, "ocr": {"text": ""},
            "scene": {"label": "cielo o acqua",
                      "tags": [{"tag": "cielo o acqua",
                                "confidence": 0.7}]},
            "colors": [{"hex": "#1e64dc", "name_it": "blu",
                        "name_en": "blue", "fraction": 0.7}]}


def analyze_fake(**kwargs):
    kwargs.setdefault("frame_extractor", lambda data, meta: fake_frames())
    kwargs.setdefault("lens_analyzer", fake_lens)
    return va.analyze_video(make_mp4(), **kwargs)


class TestMp4ParsingAndUpload(unittest.TestCase):
    def test_parse_synthetic_mp4_metadata(self):
        meta = va.parse_mp4_metadata(make_mp4())
        self.assertEqual(meta["format"], "mp4")
        self.assertEqual(meta["major_brand"], "isom")
        self.assertIn("avc1", meta["compatible_brands"])
        self.assertEqual(meta["duration_s"], 6.0)
        self.assertEqual((meta["width"], meta["height"]), (640, 360))
        self.assertEqual(meta["video_codec"], "avc1")
        self.assertTrue(meta["faststart"])
        self.assertTrue(meta["has_mdat"])
        video, audio = meta["tracks"]
        self.assertEqual(video["type"], "video")
        self.assertEqual(video["sample_count"], 180)
        self.assertEqual(video["keyframe_count"], 2)
        self.assertEqual(video["fps_estimate"], 30.0)
        self.assertEqual(video["language"], "ita")
        self.assertEqual(audio["type"], "audio")
        self.assertEqual(audio["codec"], "mp4a")
        self.assertEqual(meta["audio_tracks"], 1)

    def test_faststart_false_and_truncated_box_warning(self):
        meta = va.parse_mp4_metadata(make_mp4(faststart=False))
        self.assertFalse(meta["faststart"])
        truncated = make_mp4()[:-10]           # mdat tagliata
        meta = va.parse_mp4_metadata(truncated)
        self.assertTrue(any("troncata" in w for w in meta["warnings"]))

    def test_validate_upload_bytes_and_path(self):
        info = va.validate_upload(make_mp4(), filename="clip.mov")
        self.assertTrue(info["ok"])
        self.assertTrue(info["extension_mismatch"])   # decidono i box
        self.assertEqual(len(info["sha256"]), 64)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "video.mp4"
            path.write_bytes(make_mp4())
            info = va.validate_upload(path)
            self.assertEqual(info["filename"], "video.mp4")
            self.assertFalse(info["extension_mismatch"])

    def test_validate_upload_rejects(self):
        cases = [(b"", "empty"),
                 (b"not a video at all........", "unsupported_format"),
                 (make_mp4(), "too_large")]
        for data, code in cases:
            limits = va.VideoLimits(max_bytes=10) \
                if code == "too_large" else va.DEFAULT_LIMITS
            with self.subTest(code=code):
                with self.assertRaises(va.VideoError) as ctx:
                    va.validate_upload(data, limits=limits)
                self.assertEqual(ctx.exception.code, code)
        with self.assertRaises(va.VideoError) as ctx:
            va.validate_upload("/nonexistent/video.mp4")
        self.assertEqual(ctx.exception.code, "not_found")
        # ftyp valido ma niente moov.
        no_moov = box(b"ftyp", b"isom" + struct.pack(">I", 512) + b"isom")
        with self.assertRaises(va.VideoError) as ctx:
            va.validate_upload(no_moov + box(b"mdat", b"\x00" * 8))
        self.assertEqual(ctx.exception.code, "missing_moov")


class TestAdaptiveSampling(unittest.TestCase):
    def test_scene_change_hash_selection(self):
        frames = [{"timestamp_s": float(i),
                   "dhash": "0000000000000000" if i < 5
                   else "ffffffffffffffff", "hash_kind": "dhash"}
                  for i in range(10)]
        selected = va.select_adaptive_frames(frames, max_frames=4,
                                             scene_threshold=12)
        self.assertEqual(len(selected), 4)
        self.assertEqual(selected[0]["timestamp_s"], 0.0)
        self.assertEqual(selected[-1]["timestamp_s"], 9.0)
        self.assertGreaterEqual(
            max(f["scene_id"] for f in selected), 1)
        changed = [f for f in selected if f["scene_change"]
                   and f["index"] > 0]
        self.assertTrue(changed)
        self.assertGreater(changed[0]["scene_change_score"], 0.9)

    def test_dhash_and_hamming(self):
        rows = [[255 - x * 20 for x in range(9)] for _ in range(8)]
        self.assertEqual(va.dhash_from_gray(rows), "ffffffffffffffff")
        self.assertEqual(va.hamming_distance("ff", "00"), 8)
        self.assertIsNone(va.hamming_distance("zz", "00"))
        self.assertIsNone(va.dhash_from_gray([[1, 2]]))


class TestExtractionBackends(unittest.TestCase):
    def test_injected_extractor_and_scene_ids(self):
        out = va.extract_frames(
            make_mp4(), frame_extractor=lambda d, m: fake_frames())
        self.assertEqual(out["backend"], "injected")
        self.assertEqual(len(out["frames"]), 3)
        self.assertEqual(out["scene_count"], 2)
        self.assertEqual(out["frames"][1]["scene_id"], 1)

    def test_metadata_fallback_is_honest(self):
        out = va.extract_frames(make_mp4(), backend="metadata")
        self.assertEqual(out["backend"], "metadata")
        self.assertEqual(out["frames"], [])
        self.assertIn("nessun frame", out["note"])
        analysis = va.analyze_video(make_mp4(), backend="metadata")
        self.assertLessEqual(analysis["confidence"]["score"], 0.25)
        self.assertEqual(analysis["confidence"]["level"], "bassa")
        self.assertIn("non e' stato osservato", analysis["summary"])

    def test_auto_falls_back_to_metadata_without_decoders(self):
        with mock.patch.object(va, "_extract_opencv",
                               side_effect=ImportError("no cv2")), \
                mock.patch.object(va.shutil, "which", return_value=None):
            out = va.extract_frames(make_mp4(), backend="auto")
        self.assertEqual(out["backend"], "metadata")
        self.assertTrue(out["warnings"])

    def test_ffmpeg_backend_mocked_subprocess(self):
        def fake_run(command, capture_output, timeout, check):
            self.assertIsInstance(command, list)      # mai shell
            self.assertIn("-vf", command)
            pattern = command[-1]
            for i in range(3):
                Path(pattern.replace("%05d", f"{i + 1:05d}")) \
                    .write_bytes(b"\xff\xd8fake-jpeg" + bytes([i]))
            return subprocess.CompletedProcess(command, 0, b"", b"")

        with mock.patch.object(va.shutil, "which",
                               return_value="/usr/bin/ffmpeg"), \
                mock.patch.object(va.subprocess, "run",
                                  side_effect=fake_run):
            out = va.extract_frames(make_mp4(), backend="ffmpeg",
                                    max_frames=3)
        self.assertEqual(out["backend"], "ffmpeg")
        self.assertEqual(len(out["frames"]), 3)
        self.assertTrue(out["frames"][0]["timestamp_estimated"])

    def test_opencv_backend_mocked_lazy(self):
        gradient_down = [[255 - x * 20 for x in range(9)]
                         for _ in range(8)]
        gradient_up = [[x * 20 for x in range(9)] for _ in range(8)]
        frames = [gradient_down, gradient_down, gradient_up,
                  gradient_up]

        class FakeCapture:
            def __init__(self, path):
                self._frames = list(frames)

            def isOpened(self):
                return True

            def get(self, prop):
                return 1.0 if prop == 5 else float(len(frames))

            def read(self):
                if self._frames:
                    return True, self._frames.pop(0)
                return False, None

            def release(self):
                pass

        fake_cv2 = types.SimpleNamespace(
            VideoCapture=FakeCapture, CAP_PROP_FPS=5,
            CAP_PROP_FRAME_COUNT=7, COLOR_BGR2GRAY=6,
            cvtColor=lambda frame, code: frame,
            resize=lambda frame, size: frame,
            imencode=lambda ext, frame: (True, b"\xff\xd8jpeg-bytes"))
        with mock.patch.dict(sys.modules, {"cv2": fake_cv2}):
            out = va.extract_frames(make_mp4(), backend="opencv",
                                    max_frames=4)
        self.assertEqual(out["backend"], "opencv")
        self.assertEqual(out["scanned_frames"], 4)
        self.assertGreaterEqual(len(out["frames"]), 2)
        self.assertEqual(out["scene_count"], 2)

    def test_explicit_backend_missing_raises(self):
        with mock.patch.object(va.shutil, "which", return_value=None):
            with self.assertRaises(va.VideoError) as ctx:
                va.extract_frames(make_mp4(), backend="ffmpeg")
        self.assertEqual(ctx.exception.code, "ffmpeg_missing")


class TestAnalysisAggregation(unittest.TestCase):
    def test_aggregate_objects_text_scene_faces(self):
        analysis = analyze_fake()
        aggregate = analysis["aggregate"]
        self.assertEqual(analysis["extraction"]["backend"], "injected")
        self.assertEqual(aggregate["frames_analyzed"], 3)
        car = next(o for o in aggregate["objects"]
                   if o["label"] == "car")
        self.assertEqual(car["frames_seen"], 3)
        self.assertEqual(car["first_seen_s"], 0.0)
        self.assertEqual(car["last_seen_s"], 4.0)
        self.assertEqual(car["confidence_max"], 0.9)
        self.assertIn("Trattoria Napoli", aggregate["combined_text"])
        self.assertIn("napoli", aggregate["text_keywords"])
        self.assertEqual(aggregate["faces"]["max_in_frame"], 1)
        self.assertEqual(len(aggregate["timeline"]), 2)
        self.assertIn("car", analysis["summary"])
        self.assertTrue(analysis["search_queries"])
        # Identita' iniettata dal fake: mai nel risultato.
        blob = str(analysis)
        self.assertNotIn("Mario Rossi", blob)
        self.assertNotIn("Persona Nota", blob)
        self.assertNotIn("'embedding':", blob)
        self.assertIn("Nessuna identificazione", analysis["privacy"])

    def test_frame_search_fn_injected(self):
        def frame_search(frame):
            return {"available": True,
                    "objects": [{"label": "train", "confidence": 0.8}],
                    "scene": {"label": "stazione", "tags": []}}

        analysis = va.analyze_video(
            make_mp4(),
            frame_extractor=lambda d, m: fake_frames(),
            use_lens=False, frame_search_fn=frame_search)
        self.assertEqual(analysis["frame_analyses"][0]["source"],
                         "injected_frame_search")
        self.assertEqual(analysis["aggregate"]["objects"][0]["label"],
                         "train")

    def test_no_analyzer_confidence_capped(self):
        analysis = va.analyze_video(
            make_mp4(), frame_extractor=lambda d, m: fake_frames(),
            use_lens=False, use_frame_search=False)
        self.assertEqual(analysis["aggregate"]["frames_available"], 0)
        self.assertLessEqual(analysis["confidence"]["score"], 0.45)
        self.assertTrue(analysis["confidence"]["limitations"])

    @unittest.skipUnless(HAS_PIL, "Pillow assente")
    def test_real_lens_on_png_frames(self):
        def png(color):
            buf = io.BytesIO()
            Image.new("RGB", (120, 80), color).save(buf, format="PNG")
            return buf.getvalue()

        frames = [{"data": png((30, 100, 220)), "timestamp_s": 0.0},
                  {"data": png((20, 160, 40)), "timestamp_s": 3.0}]
        analysis = va.analyze_video(
            make_mp4(), frame_extractor=lambda d, m: frames,
            detector=lambda b: [{"label": "boat", "confidence": 0.8,
                                 "x": 0.1, "y": 0.6, "w": 0.3, "h": 0.2}],
            face_detector=lambda b: [])
        self.assertEqual(analysis["frame_analyses"][0]["source"], "lens")
        self.assertTrue(analysis["frame_analyses"][0]["available"])
        self.assertEqual(analysis["aggregate"]["objects"][0]["label"],
                         "boat")
        self.assertTrue(analysis["aggregate"]["colors"])
        # Tinte piatte blu->verde: stesso dHash, taglio visto dal
        # colore medio.
        self.assertEqual(analysis["extraction"]["scene_count"], 2)


class TestReverseSearch(unittest.TestCase):
    def test_candidates_ranked_and_identity_stripped(self):
        analysis = analyze_fake()
        candidates = [
            {"title": "Montagna innevata", "url": "https://x.test/1",
             "tags": ["snow"]},
            {"title": "Red car Trattoria Napoli",
             "url": "https://x.test/2", "tags": ["car", "boat"],
             "dhash": "0000000000000000",
             "name": "Persona Nota", "person_id": 3},
            {"title": "Red car Trattoria Napoli",
             "url": "https://x.test/2", "tags": ["car"]},  # duplicato
        ]
        out = va.reverse_search_candidates(analysis,
                                           candidates=candidates)
        self.assertTrue(out["performed"])
        self.assertEqual(len(out["results"]), 2)
        top = out["results"][0]
        self.assertEqual(top["url"], "https://x.test/2")
        self.assertEqual(top["hash_distance"], 0)
        self.assertTrue(top["near_duplicate_frame"])
        self.assertIn("da verificare", top["verdict"])
        self.assertNotIn("Persona Nota", str(out))

    def test_search_fn_injected_and_no_network_default(self):
        analysis = analyze_fake()
        calls = []

        def search_fn(query):
            calls.append(query)
            return [{"title": f"risultato {query}",
                     "url": f"https://x.test/{len(calls)}"}]

        out = va.reverse_search_candidates(analysis, search_fn=search_fn)
        self.assertTrue(calls)
        self.assertTrue(out["results"])
        # Senza iniezioni: nessuna ricerca, query dichiarate.
        plain = analyze_fake()
        self.assertFalse(plain["reverse_search"]["performed"])
        self.assertEqual(plain["reverse_search"]["results"], [])
        self.assertTrue(plain["reverse_search"]["queries"])


class TestLocalModelConfig(unittest.TestCase):
    def test_env_names_qwen_gemma_abliterated(self):
        for name, family, variant in [
                ("Qwen/Qwen3-VL-8B-Instruct", "qwen", "instruct"),
                ("google/gemma-3-12b-it", "gemma", None),
                ("utente/Qwen3-8B-abliterated", "qwen", "abliterated")]:
            with self.subTest(name=name):
                cfg = va.LocalModelConfig.from_env(
                    {"VTOOL_VIDEO_MODEL": name})
                data = cfg.to_dict()
                self.assertTrue(data["configured"])
                self.assertEqual(data["family"], family)
                self.assertEqual(data["variant"], variant)
                self.assertFalse(data["allow_download"])
                self.assertFalse(data["loaded"])
                self.assertTrue(data["lazy"])

    def test_no_download_no_load_without_loader(self):
        analysis = analyze_fake(
            env={"VTOOL_VIDEO_MODEL": "utente/modello-abliterated"})
        self.assertEqual(analysis["local_model"]["variant"],
                         "abliterated")
        self.assertFalse(analysis["local_model"]["loaded"])
        out = va.load_local_model(env={"VTOOL_VIDEO_MODEL": "Qwen/x"})
        self.assertFalse(out["loaded"])
        self.assertIn("nessun download", out["note"])
        loaded = va.load_local_model(
            env={"VTOOL_VIDEO_MODEL": "Qwen/x"},
            loader=lambda name: {"backend": name})
        self.assertTrue(loaded["loaded"])
        self.assertEqual(loaded["backend"], {"backend": "Qwen/x"})

    def test_available_declares_privacy_and_model(self):
        status = va.available(env={})
        for key in ("opencv", "ffmpeg", "pil", "lens", "frame_search"):
            self.assertIn(key, status)
        self.assertFalse(status["local_model"]["configured"])
        self.assertIn("Nessuna identificazione", status["privacy"])


class TestChat(unittest.TestCase):
    def setUp(self):
        self.session = va.VideoSession(
            make_mp4(),
            frame_extractor=lambda d, m: fake_frames(),
            lens_analyzer=fake_lens,
            env={"VTOOL_VIDEO_MODEL": "google/gemma-3-12b-it"})

    def test_chat_intents(self):
        cases = [
            ("Descrivi il video", "describe", "MP4"),
            ("Quanto dura? Che codec ha?", "dimensions", "avc1"),
            ("Che oggetti ci sono?", "objects", "car"),
            ("Quando compare car?", "when_object", "0.0s"),
            ("Che testo si legge?", "ocr", "Napoli"),
            ("Quanti volti ci sono?", "faces", "presenza"),
            ("Quante scene ci sono?", "timeline", "scena"),
            ("Che scena è?", "scene", "euristica"),
            ("Che colori ci sono?", "colors", "rosso"),
            ("Quanto è affidabile l'analisi?", "confidence",
             "Confidenza"),
            ("Che modello locale è configurato?", "local_model",
             "gemma"),
            ("Cerca candidati simili", "reverse_search", "Query"),
        ]
        for question, intent, needle in cases:
            with self.subTest(question=question):
                reply = self.session.ask(question)
                self.assertEqual(reply["intent"], intent)
                self.assertIn(needle, reply["answer"])
        self.assertEqual(len(self.session.history), len(cases))

    def test_chat_refuses_identification(self):
        reply = self.session.ask("Chi è la persona nel video?")
        self.assertEqual(reply["intent"], "privacy_identity")
        self.assertIn("Non identifico", reply["answer"])

    def test_chat_honest_metadata_only_and_fallback(self):
        analysis = va.analyze_video(make_mp4(), backend="metadata")
        reply = va.chat_about_video(analysis, "Che oggetti ci sono?")
        self.assertIn("fallback metadati", reply["answer"])
        self.assertEqual(va.chat_about_video(analysis, "")["intent"],
                         "help")
        reply = va.chat_about_video(analysis, "Senso della vita?")
        self.assertEqual(reply["intent"], "fallback")


if __name__ == "__main__":
    unittest.main()
