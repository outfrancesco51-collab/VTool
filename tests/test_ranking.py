"""Test unitari VTool: fuzzy matching e agente RL (nessuna rete)."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vtool.core import fuzzy_score, rank, VideoResult
from vtool.rl import ContextualBandit, bucketize


class TestFuzzyScore(unittest.TestCase):
    def test_exact_title_scores_high(self):
        self.assertGreater(fuzzy_score("video ep 3", "Video Ep 3 - Finale"),
                           0.7)

    def test_unrelated_scores_low(self):
        self.assertLess(fuzzy_score("video ep 3", "Ricetta della pasta"),
                        0.3)

    def test_channel_name_match(self):
        score = fuzzy_score("Mario Rossi", "Nuovo gameplay",
                            channel="Mario Rossi")
        self.assertGreater(score, 0.4)

    def test_episode_number_bonus(self):
        right = fuzzy_score("serie ep 5", "Serie Ep 5")
        wrong = fuzzy_score("serie ep 5", "Serie Ep 9")
        self.assertGreater(right, wrong)

    def test_empty_query(self):
        self.assertEqual(fuzzy_score("", "Qualsiasi titolo"), 0.0)


class TestBandit(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "rl.json"
        self.bandit = ContextualBandit(state_path=self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_positive_feedback_raises_bonus(self):
        state = bucketize(0.9, 2_000_000, 300, "youtube")
        before = self.bandit.bonus(state)
        for _ in range(5):
            self.bandit.update(state, 1.0)
        self.assertGreater(self.bandit.q[state], 0.3)
        self.assertGreaterEqual(self.bandit.bonus(state), before - 0.05)

    def test_negative_feedback_lowers_q(self):
        state = bucketize(0.2, 10, 30, "youtube")
        self.bandit.update(state, -1.0)
        self.assertLess(self.bandit.q[state], 0)

    def test_persistence_roundtrip(self):
        state = bucketize(0.8, 100_000, 600, "youtube")
        self.bandit.update(state, 1.0)
        reloaded = ContextualBandit(state_path=self.path)
        self.assertAlmostEqual(reloaded.q[state], self.bandit.q[state])
        self.assertEqual(reloaded.total_feedback, 1)

    def test_bucketize_labels(self):
        key = bucketize(0.95, 5_000_000, 45, "YouTube")
        self.assertEqual(key, "match:alto|pop:virale|dur:short|youtube")


class TestRank(unittest.TestCase):
    def test_best_match_first(self):
        results = [
            VideoResult(id="1", title="Altro contenuto", url="https://x/1"),
            VideoResult(id="2", title="Video Ep 3", url="https://x/2",
                        channel="Canale"),
        ]
        ranked = rank(results, "video ep 3")
        self.assertEqual(ranked[0].id, "2")


if __name__ == "__main__":
    unittest.main()


class TestAdvancedRL(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "rl.json"
        self.bandit = ContextualBandit(state_path=self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_feature_vector_normalized(self):
        from vtool.rl import extract_features
        fv = extract_features(text_score=0.9, channel_score=0.8,
                              views=5_000_000, duration=600,
                              upload_date="20261201", vision_signal=0.7,
                              detections=[{"label": "person"}])
        for value in fv.as_list():
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 1.0)
        self.assertGreater(fv.log_views, 0.9)
        self.assertGreater(fv.recency, 0.9)

    def test_extended_bucketize(self):
        key = bucketize(0.9, 2_000_000, 300, "youtube",
                        channel_score=0.9, upload_date="20261201",
                        vision_signal=0.8)
        self.assertIn("chan:alto", key)
        self.assertIn("vis:forte", key)
        self.assertTrue(key.endswith("|youtube"))

    def test_event_rewards_and_shaping(self):
        from vtool.rl import shaped_reward
        self.assertEqual(shaped_reward("download"), 1.4)
        self.assertLess(shaped_reward("dislike"), 0)
        watched = shaped_reward("open", watch_seconds=540, duration=600)
        abandoned = shaped_reward("open", watch_seconds=3, duration=600)
        self.assertGreater(watched, abandoned)

    def test_replay_and_epsilon_decay(self):
        from vtool.rl import extract_features
        fv = extract_features(text_score=0.9, views=100_000, duration=300)
        eps_before = self.bandit.epsilon
        for _ in range(20):
            self.bandit.update("s1", event="download", features=fv)
        self.assertEqual(len(self.bandit.replay), 20)
        self.assertLess(self.bandit.epsilon, eps_before)
        self.assertGreater(self.bandit.q["s1"], 0.5)
        stats = self.bandit.stats()
        self.assertEqual(stats["eventi"]["download"], 20)
        self.assertGreater(stats["reward_media"], 0)

    def test_linear_generalization(self):
        from vtool.rl import extract_features
        good = extract_features(text_score=1.0, channel_score=1.0,
                                views=1_000_000, duration=600)
        bad = extract_features(text_score=0.0, channel_score=0.0,
                               views=0, duration=30)
        for _ in range(15):
            self.bandit.update("good", event="like", features=good)
            self.bandit.update("bad", event="dislike", features=bad)
        self.assertGreater(self.bandit.predict("mai-visto", good),
                           self.bandit.predict("mai-visto", bad))

    def test_v1_state_migration(self):
        import json
        self.path.write_text(json.dumps({
            "q": {"vecchio": 0.7}, "counts": {"vecchio": 3},
            "total_feedback": 3}), encoding="utf-8")
        migrated = ContextualBandit(state_path=self.path)
        self.assertAlmostEqual(migrated.q["vecchio"], 0.7)
        migrated.update("vecchio", 1.0)
        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(data["version"], 3)


class TestVisionHelpers(unittest.TestCase):
    def test_query_relevance_mapping(self):
        from vtool.vision import query_relevance
        dets = [{"label": "truck", "confidence": 0.9},
                {"label": "person", "confidence": 0.8}]
        self.assertGreater(query_relevance(dets, "camion in autostrada"), 0)
        self.assertEqual(query_relevance(dets, "ricetta pasta"), 0.0)
        self.assertEqual(query_relevance([], "camion"), 0.0)

    def test_nms_deduplicates(self):
        from vtool.vision import _nms
        dets = [
            {"label": "car", "confidence": 0.9,
             "x1": 0.1, "y1": 0.1, "x2": 0.5, "y2": 0.5},
            {"label": "car", "confidence": 0.8,
             "x1": 0.11, "y1": 0.11, "x2": 0.51, "y2": 0.51},
            {"label": "person", "confidence": 0.7,
             "x1": 0.6, "y1": 0.6, "x2": 0.8, "y2": 0.9},
        ]
        self.assertEqual(len(_nms(dets)), 2)

    def test_analyze_thumbnail_without_url(self):
        from vtool.vision import analyze_thumbnail
        out = analyze_thumbnail("")
        self.assertEqual(out["signal"], 0.0)
        self.assertIn("error", out)


class TestProfilesExportScoring(unittest.TestCase):
    """v0.3: profili, export/import, scoring matematico, feedback."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "rl.json"
        self.bandit = ContextualBandit(state_path=self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_feedback_weights_are_strong(self):
        from vtool.rl import EVENT_REWARDS, shaped_reward
        self.assertGreaterEqual(EVENT_REWARDS["like"], 1.0)
        self.assertLessEqual(EVENT_REWARDS["dislike"], -1.0)
        self.assertGreater(EVENT_REWARDS["perfect"],
                           EVENT_REWARDS["like"])
        self.assertLess(EVENT_REWARDS["block_channel"],
                        EVENT_REWARDS["dislike"])
        self.assertGreater(shaped_reward("favorite"), 1.5)

    def test_single_like_moves_q_immediately(self):
        state = bucketize(0.9, 1000, 300, "youtube")
        self.bandit.update(state, event="like")
        self.assertGreater(self.bandit.q[state], 0.15)

    def test_block_and_favorite_channel(self):
        self.bandit.block_channel("Canale X")
        self.assertTrue(self.bandit.is_blocked("canale x"))
        self.assertEqual(self.bandit.channel_adjustment("Canale X"), -0.5)
        self.bandit.favorite_channel("Canale Y")
        self.assertEqual(self.bandit.channel_adjustment("canale y"), 0.05)

    def test_intensity_and_reset(self):
        self.assertEqual(self.bandit.set_intensity(99), 5.0)
        self.assertEqual(self.bandit.set_intensity(0), 0.1)
        self.bandit.update("s", event="like")
        self.bandit.reset_learning()
        self.assertEqual(self.bandit.total_feedback, 0)
        self.assertEqual(self.bandit.q, {})

    def test_export_import_roundtrip_and_checksum(self):
        state = bucketize(0.9, 1000, 300, "youtube")
        self.bandit.update(state, event="perfect")
        dest = Path(self.tmp.name) / "export.json"
        info = self.bandit.export_state(dest)
        self.assertTrue(info["checksum"])
        other = ContextualBandit(
            state_path=Path(self.tmp.name) / "other.json")
        other.import_state(dest)
        self.assertAlmostEqual(other.q[state], self.bandit.q[state])
        # Checksum manomesso -> rifiutato
        import json
        doc = json.loads(dest.read_text())
        doc["state"]["q"]["hack"] = 99
        dest.write_text(json.dumps(doc))
        with self.assertRaises(ValueError):
            other.import_state(dest)

    def test_profile_names_sanitized(self):
        from vtool.rl import sanitize_profile
        self.assertEqual(sanitize_profile("Musica Rock!"), "musica-rock")
        self.assertEqual(sanitize_profile(""), "default")
        self.assertEqual(sanitize_profile("../../etc"), "etc")

    def test_mathematical_score_breakdown(self):
        from vtool.core import mathematical_score, _idf_map, SCORE_WEIGHTS
        self.assertAlmostEqual(sum(SCORE_WEIGHTS.values()), 1.0)
        r = VideoResult(id="1", title="Video Ep 3 finale",
                        url="https://youtube.com/watch?v=1",
                        channel="Mario", views=500_000, duration=600,
                        upload_date="20261201")
        breakdown = mathematical_score(r, "video ep 3", _idf_map([r]),
                                       self.bandit)
        self.assertGreaterEqual(r.score, 0.0)
        self.assertLessEqual(r.score, 1.0)
        self.assertIn("componenti", breakdown)
        self.assertIn("contributi", breakdown)
        # Canale bloccato: penalita visibile
        self.bandit.block_channel("Mario")
        mathematical_score(r, "video ep 3", _idf_map([r]), self.bandit)
        self.assertEqual(r.score_breakdown["aggiustamento_canale"], -0.5)

    def test_scene_description_without_identity(self):
        from vtool.vision import describe_scene
        text = describe_scene(
            [{"label": "person", "confidence": 0.9},
             {"label": "laptop", "confidence": 0.8},
             {"label": "cup", "confidence": 0.6}],
            [{"area": 0.12, "center": [0.5, 0.4]}])
        self.assertIn("persona", text)
        self.assertIn("laptop", text)
        self.assertIn("tazza", text)


class TestProvidersV04(unittest.TestCase):
    def test_parse_dailymotion(self):
        from vtool.providers import parse_dailymotion
        out = parse_dailymotion({"list": [{
            "id": "x1", "title": "Video Ep 3",
            "url": "https://www.dailymotion.com/video/x1",
            "owner": {"screenname": "Mario"},
            "duration": 120, "views_total": 5000,
            "thumbnail_360_url": "https://img/x.jpg",
            "created_time": 1700000000}]})
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["platform"], "dailymotion")
        VideoResult(**out[0])  # compatibilità campi

    def test_parse_archive_and_commons(self):
        from vtool.providers import parse_archive, parse_commons
        arc = parse_archive({"response": {"docs": [{
            "identifier": "film1", "title": "Film", "creator": "A",
            "downloads": 10}]}})
        self.assertEqual(arc[0]["platform"], "archive")
        com = parse_commons({"query": {"pages": {"1": {
            "title": "File:Video.webm",
            "imageinfo": [{"url": "https://up/v.webm",
                           "thumburl": "https://up/t.jpg",
                           "descriptionurl": "https://commons/v"}]}}}})
        self.assertEqual(com[0]["platform"], "commons")

    def test_search_all_isolates_errors(self):
        from vtool.providers import search_all
        def fetcher(url):
            if "dailymotion" in url:
                raise RuntimeError("down")
            return {"response": {"docs": [
                {"identifier": "a", "title": "Video Ep 3"}]}}
        results, errors = search_all(
            "video ep 3", sites=["dailymotion", "archive"],
            fetcher=fetcher)
        self.assertEqual(len(results), 1)
        self.assertIn("dailymotion", errors)


class TestScoringBeta(unittest.TestCase):
    def test_beta_rank_and_breakdown(self):
        from vtool.scoring import beta_rank, compare_engines
        results = [
            VideoResult(id="1", title="Altro", url="https://x/1"),
            VideoResult(id="2", title="Video Ep 3 Finale",
                        url="https://x/2", channel="Canale",
                        views=100000, duration=600),
        ]
        ranked = beta_rank(results, "video ep 3")
        self.assertEqual(ranked[0].id, "2")
        self.assertEqual(ranked[0].score_breakdown["motore"], "beta")
        ab = compare_engines({"finale": 0.5},
                             ranked[0].score_breakdown)
        self.assertIn("delta", ab)

    def test_hashing_embedding_cosine(self):
        from vtool.scoring import hashing_embedding, cosine
        a = hashing_embedding("truck simulator gameplay")
        b = hashing_embedding("truck simulator")
        c = hashing_embedding("ricetta pasta")
        self.assertGreater(cosine(a, b), cosine(a, c))


class TestSettingsQualityImages(unittest.TestCase):
    def test_settings_roundtrip_clamp(self):
        from vtool.settings import load_settings, update_settings
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "settings.json"
            s = update_settings({"scoring_engine": "beta",
                                 "beta_8k": True,
                                 "training_intensity": 99,
                                 "rl_engine": "ppo"}, path=path)
            self.assertEqual(s.scoring_engine, "beta")
            self.assertTrue(s.beta_8k)
            self.assertLessEqual(s.training_intensity, 5.0)
            self.assertEqual(load_settings(path).rl_engine, "ppo")

    def test_quality_8k_badges(self):
        from vtool.quality import classify_resolution, is_8k, \
            upscale_suspicion
        self.assertTrue(is_8k(7680, 4320))
        self.assertFalse(is_8k(7680, 2160))
        self.assertEqual(classify_resolution(7680, 4320), "8K")
        suspect = upscale_suspicion(7680, 4320, bitrate_bps=2_000_000,
                                    sharpness=5, highfreq=0.001)
        self.assertIn("sospetto", suspect["badge"])

    def test_images_parse_and_rank(self):
        from vtool.images import parse_openverse, rank_images, \
            analyze_pixels
        imgs = parse_openverse({"results": [{
            "id": "i1", "title": "Mario Rossi ritratto",
            "url": "https://img/m.jpg", "thumbnail": "https://img/t.jpg",
            "creator": "Foto", "license": "by", "width": 800,
            "height": 600}]})
        ranked = rank_images(imgs, "Mario Rossi")
        self.assertGreater(ranked[0].score, 0.3)
        # PNG 1x1 header-only: fallback dimensioni senza OpenCV
        import struct, zlib
        ihdr = struct.pack(">IIBBBBB", 640, 480, 8, 2, 0, 0, 0)
        chunk = b"IHDR" + ihdr
        png = (b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + chunk
               + struct.pack(">I", zlib.crc32(chunk) & 0xffffffff))
        info = analyze_pixels(png)
        self.assertEqual((info.get("width"), info.get("height")),
                         (640, 480))


class TestDRLPPO(unittest.TestCase):
    def test_agents_step_synthetic(self):
        from vtool.drl import make_agent
        feats = [0.9, 0.8, 0.5, 0.7, 0.6, 0.4, 0.3, 1.0]
        for engine in ("drl", "ppo"):
            with tempfile.TemporaryDirectory() as tmp:
                import vtool.drl as drl
                old = drl.PROFILES_DIR if hasattr(drl, "PROFILES_DIR") else None
                agent = make_agent(engine, profile="testv04")
                before = agent.predict_features(feats)
                for _ in range(5):
                    agent.update_features(feats, event="like")
                after = agent.predict_features(feats)
                self.assertIsInstance(before, float)
                self.assertIsInstance(after, float)
                self.assertIn("engine", agent.stats())


class TestQueryAnalysis(unittest.TestCase):
    """Rilevamento avanzato parole chiave (v0.4.1), offline."""

    def test_lyon_among_us_city_and_game(self):
        from vtool.query import analyze_query
        a = analyze_query("Lyon among us")
        self.assertIn("Among Us", a.entity_values("gioco"))
        self.assertIn("Lyon", a.entity_values("citta"))
        texts = [v.text for v in a.variants]
        self.assertTrue(any("Among Us" in t and "Lyon" in t
                            for t in texts))

    def test_video_gattini_split_and_synonyms(self):
        from vtool.query import analyze_query, normalize_text, stem
        self.assertEqual(normalize_text("video-gattini"), "video gattini")
        self.assertEqual(normalize_text("AmongUs"), "among us")
        self.assertEqual(stem("gattini"), stem("gatto"))
        self.assertEqual(stem("video"), "video")
        a = analyze_query("video-gattini")
        self.assertEqual(a.keywords, ["video", "gattini"])
        self.assertIn("kittens", a.synonyms["gattini"])
        self.assertTrue(any("kittens" in v.text for v in a.variants))

    def test_typo_correction_and_episode(self):
        from vtool.query import analyze_query
        a = analyze_query("amongs us gattni ep 3")
        self.assertEqual(a.corrections.get("amongs"), "among")
        self.assertIn("Among Us", a.entity_values("gioco"))
        self.assertEqual(a.episode, 3)
        b = analyze_query("Minecraft s01e02 parte 2 4k italiano 2024")
        self.assertEqual((b.season, b.episode, b.part), (1, 2, 2))
        self.assertEqual(b.quality, "2160p")
        self.assertEqual(b.language, "it")
        self.assertEqual(b.year, 2024)

    def test_rrf_fusion_and_plan(self):
        from vtool.query import (analyze_query, build_search_plan,
                                 reciprocal_rank_fusion)
        a = analyze_query("video-gattini")
        plan = build_search_plan(a)
        self.assertEqual(plan[0].number, 1)
        self.assertTrue(plan[-1].dynamic)
        r1 = [{"url": "u1"}, {"url": "u2"}, {"url": "u3"}]
        r2 = [{"url": "u2"}, {"url": "u4"}]
        fused = reciprocal_rank_fusion([(r1, 1.0), (r2, 0.85)])
        self.assertEqual(fused[0]["url"], "u2")  # presente in entrambi
        self.assertEqual(fused[0]["found_in_passes"], [1, 2])
        self.assertGreater(fused[0]["rrf_score"], 0)

    def test_deep_search_multipass_offline(self):
        from vtool.core import VideoResult, search_deep
        calls = []

        def fake_search(q, limit, sites):
            calls.append(q)
            if "kittens" in q:
                return [VideoResult(id="k1", title="Funny kittens video",
                                    url="https://x/k1", channel="Cats")]
            if "gattini" in q:
                return [VideoResult(id="g1", title="Video gattini teneri",
                                    url="https://x/g1", channel="Mici"),
                        VideoResult(id="k1", title="Funny kittens video",
                                    url="https://x/k1", channel="Cats")]
            return [VideoResult(id="z1", title="Altro video",
                                url="https://x/z1", channel="Varie")]

        results = search_deep("video-gattini", limit=10,
                              search_fn=fake_search)
        self.assertGreaterEqual(len(calls), 2)       # multi-pass vero
        urls = [r.url for r in results]
        self.assertEqual(len(urls), len(set(urls)))  # deduplicati
        top = results[0]
        self.assertTrue(top.matched_keywords)
        self.assertTrue(top.found_in_passes)

    def test_settings_deep_defaults(self):
        from vtool.settings import Settings
        s = Settings.from_dict({"deep_search": False, "max_variants": 99})
        self.assertFalse(s.deep_search)
        self.assertEqual(s.max_variants, 16)
        self.assertTrue(Settings().deep_search)
