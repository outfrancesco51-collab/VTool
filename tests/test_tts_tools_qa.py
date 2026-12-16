import tempfile
import unittest
from pathlib import Path

from vtool.qa import run_qa
from vtool.settings import Settings
from vtool.tools_extra import (canonical_url, chapters_from_description,
                               clean_transcript, convert_subtitles,
                               dedupe_urls, find_duplicates, playlist_m3u,
                               safe_filename)
from vtool.tts import (TTSConfig, backend_status, chunk_text,
                       normalize_for_speech, speech_plan, synthesize)

SRT = "1\n00:00:01,000 --> 00:00:02,500\nCiao mondo\n\n" \
      "2\n00:00:03,000 --> 00:00:04,000\nSeconda riga\n"


class TestTTS(unittest.TestCase):
    def test_normalize_navigator(self):
        t = normalize_for_speech("Sig. Rossi, 2,5 km https://x.it/a")
        self.assertIn("Signor Rossi", t)
        self.assertIn("2 virgola 5 chilometri", t)
        self.assertNotIn("x.it", t)

    def test_chunk_and_plan(self):
        chunks = chunk_text("Frase uno. " * 40, max_chars=60)
        self.assertTrue(all(len(c) <= 60 for c in chunks))
        plan = speech_plan("Ciao Francy")
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["lang"], "it-IT")
        self.assertIn("Google italiano", plan["prefer_voices"])

    def test_backends_honest(self):
        st = backend_status(TTSConfig(piper_model="/nope.onnx"))
        self.assertTrue(st["webspeech"])
        self.assertFalse(st["piper"])
        out = synthesize("ciao", cfg=TTSConfig(backend="piper",
                                               piper_model="/nope.onnx"))
        self.assertFalse(out["ok"])
        self.assertFalse(synthesize("")["ok"])

    def test_settings_tts_clamp(self):
        s = Settings.from_dict({"tts_rate": 99, "tts_backend": "auto",
                                "tts_backend_bad": "x"})
        self.assertEqual(s.tts_rate, 2.0)
        self.assertEqual(s.tts_backend, "auto")


class TestToolsExtra(unittest.TestCase):
    def test_subtitles_roundtrip_shift(self):
        out = convert_subtitles(SRT, "vtt", shift_ms=500)
        self.assertEqual(out["cues"], 2)
        self.assertIn("WEBVTT", out["content"])
        self.assertIn("00:00:01.500", out["content"])
        back = convert_subtitles(out["content"], "srt")
        self.assertEqual(back["cues"], 2)

    def test_transcript_chapters(self):
        self.assertEqual(clean_transcript(SRT),
                         "Ciao mondo Seconda riga")
        ch = chapters_from_description("0:00 Intro\n1:23:45 Finale\n")
        self.assertEqual(ch[1]["start_s"], 5025)

    def test_urls_names_playlist(self):
        self.assertEqual(canonical_url("HTTPS://X.it/a?utm_source=z&b=1#t"),
                         "https://x.it/a?b=1")
        self.assertEqual(len(dedupe_urls(
            ["https://x.it/a?si=1", "https://x.it/a"])), 1)
        self.assertEqual(safe_filename('a/b: c*?"<>|'), "a_b_ c")
        self.assertIn("#EXTM3U", playlist_m3u(
            [{"title": "T", "url": "https://x", "duration": 3}]))

    def test_duplicates(self):
        with tempfile.TemporaryDirectory() as td:
            Path(td, "a.bin").write_bytes(b"same")
            Path(td, "b.bin").write_bytes(b"same")
            Path(td, "c.bin").write_bytes(b"diff")
            out = find_duplicates(td)
            self.assertEqual(out["duplicate_groups"], 1)
            self.assertEqual(out["wasted_bytes"], 4)


class TestQA(unittest.TestCase):
    def test_qa_quick(self):
        report = run_qa(quick=True)
        self.assertTrue(report["ok"], report["checks"])
        self.assertEqual(report["passed"], report["total"])


if __name__ == "__main__":
    unittest.main()


class TestApiIntegrationsComputer(unittest.TestCase):
    def test_dispatch(self):
        from vtool.api import dispatch
        code, out = dispatch("GET", "/api/v2/health")
        self.assertEqual(code, 200); self.assertTrue(out["ok"])
        code, out = dispatch("GET", "/v1/models")
        self.assertEqual(code, 200); self.assertTrue(out["data"])
        code, out = dispatch("POST", "/v1/chat/completions",
                             {"messages": [{"role": "user",
                                            "content": "ciao"}]})
        self.assertEqual(code, 200); self.assertTrue(out["choices"])
        self.assertEqual(dispatch("GET", "/nope")[0], 404)

    def test_opencode_strata_config(self):
        from vtool.integrations import (detect_integrations,
                                        opencode_config,
                                        strata_connect_guide)
        cfg = opencode_config("qwen3-coder")
        self.assertEqual(cfg["model"], "strata/qwen3-coder")
        self.assertIn("baseURL", cfg["provider"]["strata"]["options"])
        self.assertIn("strata", detect_integrations())
        self.assertTrue(strata_connect_guide()["steps"])

    def test_computer_tools(self):
        from vtool.computer_tools import (disk_info, quick_benchmark,
                                          scan_game_library, system_info)
        self.assertIn("os", system_info())
        self.assertTrue(disk_info())
        self.assertIn("games", scan_game_library())
        self.assertGreater(quick_benchmark(1)["sha256_mb_s"], 0)


class TestVisionProImageGen(unittest.TestCase):
    def test_tracker_anonymous_objects(self):
        from vtool.vision_pro import YoloConfig, track_detections
        frames = [[{"class": "car", "conf": 0.9,
                    "bbox": [10 + i * 8, 20, 60 + i * 8, 60]}]
                  for i in range(10)]
        out = track_detections(frames)
        self.assertEqual(out["tracks_total"], 1)
        self.assertEqual(out["by_class"], {"car": 1})
        self.assertIn("no identificazione", out["privacy"])
        plan = YoloConfig(model="yolo11l").plan()
        self.assertEqual(plan["spec"]["tier"], "large")
        self.assertFalse(plan["ready"])  # nessun download automatico

    def test_imagegen_qwen21_finetune(self):
        from vtool.image_gen import (IMAGE_CATALOG, FinetuneConfig,
                                     ImageGenConfig, finetune_plan,
                                     scan_dataset)
        self.assertIn("Qwen/Qwen-Image-2.1", IMAGE_CATALOG)
        self.assertEqual(ImageGenConfig().resolved()["steps"], 8)
        plan = finetune_plan(FinetuneConfig(dataset_dir="/nope"))
        self.assertIn("train_dreambooth_lora", plan["command"])
        self.assertFalse(scan_dataset("/nope")["ready"])


class TestStreamingSearchAI(unittest.TestCase):
    def test_player_party_webrtc(self):
        from vtool.streaming import (WatchParty, WebRTCSignaling,
                                     classify_source)
        self.assertEqual(classify_source(
            "https://youtu.be/abcdefghijk")["kind"], "youtube-embed")
        self.assertFalse(classify_source("https://x.it/page")["ok"])
        party = WatchParty()
        created = party.create("Serata", "Francy",
                               "https://cdn.example.com/film.m3u8")
        self.assertTrue(created["ok"])
        room = created["room"]["id"]
        guest = party.join(room, "Ospite")
        self.assertTrue(party.chat(room, guest["member_id"],
                                   "ciao!")["ok"])
        self.assertTrue(party.control(room, guest["member_id"],
                                      "play")["ok"])
        sig = WebRTCSignaling()
        a = sig.register(room, "A"); b = sig.register(room, "B")
        self.assertTrue(sig.send(a["peer_id"], b["peer_id"], "offer",
                                 {"sdp": "x"})["ok"])
        self.assertEqual(len(sig.poll(b["peer_id"])["messages"]), 1)

    def test_search_ai_local_fallback(self):
        from vtool.search_ai import ai_search, provider_status
        self.assertTrue(provider_status()["local_rag"])
        out = ai_search("cosa hai trovato?", provider="local")
        self.assertTrue(out["ok"])
        self.assertEqual(out["provider"], "local_rag")


class TestQualityThemes(unittest.TestCase):
    def test_8k_only_if_source(self):
        from vtool.streaming import quality_ladder, select_quality
        self.assertFalse(quality_ladder(1080)["has_8k"])
        self.assertTrue(quality_ladder(4320)["has_8k"])
        out = select_quality("best", variants=[4320, 2160, 1080],
                             bandwidth_mbps=20)
        self.assertEqual(out["chosen"]["height"], 1440 if False else 1080)

    def test_themes_files(self):
        from pathlib import Path
        root = Path(__file__).resolve().parent.parent
        themes = (root / "frontend/src/themes.ts").read_text()
        for name in ("natale", "halloween", "inverno", "capodanno",
                     "primavera", "estate", "autunno", "mono"):
            self.assertIn(name, themes)
        sounds = (root / "frontend/src/sounds.ts").read_text()
        for name in ("bone-rattle", "ghost-wail", "thunder", "jingle",
                     "firework"):
            self.assertIn(name, sounds)


class TestMusicPlayer(unittest.TestCase):
    def test_library_playlist_queue(self):
        import tempfile
        from pathlib import Path
        from vtool.music_player import MusicLibrary, download_audio_plan
        with tempfile.TemporaryDirectory() as td:
            Path(td, "Artista - Brano.mp3").write_bytes(b"x")
            Path(td, "Altro.flac").write_bytes(b"y")
            lib = MusicLibrary(Path(td) / "state.json")
            self.assertEqual(lib.import_dirs([td])["library"], 2)
            found = lib.search("brano")
            self.assertEqual(found[0]["artist"], "Artista")
            lib.playlist("mix", [found[0]["id"]])
            self.assertTrue(lib.play(playlist="mix")["ok"])
            self.assertTrue(lib.control("pause")["ok"])
        self.assertFalse(download_audio_plan("https://x")["ok"])
        self.assertTrue(download_audio_plan(
            "https://x", rights_confirmed=True)["ok"])
