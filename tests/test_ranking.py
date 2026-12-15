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
        self.assertEqual(shaped_reward("download"), 1.0)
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
        self.assertEqual(data["version"], 2)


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
