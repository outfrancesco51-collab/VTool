"""Test agente ibrido DQN+PPO+tabulare+ensemble (offline, deterministici).

Tutto in directory temporanee (state_dir): nessun accesso a ~/.vtool,
nessuna rete. Profilo mai "default" per evitare la migrazione legacy
del bandit tabulare verso ~/.vtool/rl_state.json.
"""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vtool import drl
from vtool.hybrid_agent import HybridAgent, make_hybrid_agent, \
    normalize_prediction
from vtool.rl import bucketize, extract_features

CTX = "match:alto|pop:alta|dur:media|youtube"
CTX_ALT = "match:alto|pop:alta|dur:media|archive"
FV = extract_features(text_score=0.9, channel_score=0.8, views=100_000,
                      duration=300, vision_signal=0.5)
STATE = bucketize(0.9, 100_000, 300, "youtube")
HAS_NUMPY = drl.np is not None


def const(value):
    return lambda state, features: value


class HybridTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self._counter = 0

    def tearDown(self):
        self.tmp.cleanup()

    def make(self, name=None, **kwargs):
        self._counter += 1
        kwargs.setdefault("profile", "test-hybrid")
        kwargs.setdefault("seed", 7)
        kwargs.setdefault("state_dir",
                          Path(self.tmp.name) / (name or f"a{self._counter}"))
        return HybridAgent(**kwargs)

    def make_custom(self, members, **kwargs):
        return self.make(enable_tabular=False, enable_dqn=False,
                         enable_ppo=False, extra_members=members, **kwargs)


class TestNormalizationAndValidation(HybridTestCase):
    def test_ppo_adjustment_rescaled_to_reward_scale(self):
        self.assertAlmostEqual(normalize_prediction("ppo", 0.0), 0.0)
        # atanh(0.15/0.3) = atanh(0.5)
        self.assertAlmostEqual(normalize_prediction("ppo", 0.15),
                               math.atanh(0.5))
        self.assertGreater(normalize_prediction("ppo", 0.27), 1.4)
        self.assertLess(normalize_prediction("ppo", -0.27), -1.4)
        # Tabulare/DQN gia in scala reward: solo clipping.
        self.assertEqual(normalize_prediction("dqn", 9.0), 2.5)
        self.assertEqual(normalize_prediction("tabular", -9.0), -2.5)
        self.assertEqual(normalize_prediction("custom", float("nan")), 0.0)

    def test_validation_errors(self):
        with self.assertRaises(ValueError):
            self.make_custom({})
        with self.assertRaises(ValueError):
            self.make(extra_members={"dqn": const(0.0)})
        with self.assertRaises(TypeError):
            self.make_custom({"rotto": object()})
        with self.assertRaises(ValueError):
            self.make_custom({"a": const(0.0)},
                             prior_weights={"a": 0.0})
        agent = self.make_custom({"a": const(0.0)})
        with self.assertRaises(ValueError):
            agent.update(CTX, float("nan"))
        with self.assertRaises(ValueError):
            agent.update(CTX, float("inf"))

    def test_nonfinite_features_are_sanitized(self):
        agent = self.make_custom({"a": const(0.5)})
        self.assertTrue(math.isfinite(
            agent.predict(CTX, [float("nan"), float("inf")])))
        self.assertTrue(math.isfinite(agent.predict_features(None)))


class TestMetaControllerWeights(HybridTestCase):
    def test_performance_shifts_weight_to_better_member(self):
        agent = self.make_custom({"good": const(1.0), "bad": const(-1.0)})
        self.assertAlmostEqual(agent.weights(CTX)["good"], 0.5, delta=0.05)
        for _ in range(20):
            agent.update(CTX, 1.0)
        weights = agent.weights(CTX)
        self.assertGreater(weights["good"], 0.9)
        self.assertAlmostEqual(sum(weights.values()), 1.0)
        self.assertGreater(agent.predict(CTX), 0.8)
        # Pavimento di esplorazione: il membro scarso non muore del tutto.
        self.assertGreaterEqual(weights["bad"],
                                agent.config["weight_floor"] / 2 - 1e-9)
        self.assertLess(weights["bad"], 0.1)

    def test_weight_breakdown_components_sum_to_score(self):
        agent = self.make_custom({"a": const(1.0), "b": const(-0.5)})
        for _ in range(5):
            agent.update(CTX, 0.8)
        for row in agent.rank_members(CTX):
            self.assertAlmostEqual(sum(row["components"].values()),
                                   row["score"])
            for key in ("hedge", "performance", "ema", "calibration_ece",
                        "calibration_brier", "ucb", "outlier"):
                self.assertIn(key, row["components"])
        ranked = agent.rank_members(CTX)
        self.assertGreaterEqual(ranked[0]["weight"], ranked[1]["weight"])

    def test_context_specific_weights(self):
        def member_a(state, features):
            return 1.0 if state.endswith("youtube") else -1.0

        def member_b(state, features):
            return -1.0 if state.endswith("youtube") else 1.0

        agent = self.make_custom({"a": member_a, "b": member_b})
        for _ in range(20):
            agent.update(CTX, 1.0)
            agent.update(CTX_ALT, 1.0)
        # Globalmente pari, ma per contesto vince chi li azzecca.
        self.assertGreater(agent.weights(CTX)["a"], 0.7)
        self.assertGreater(agent.weights(CTX_ALT)["b"], 0.6)
        self.assertGreater(agent.weights(CTX)["a"],
                           agent.weights(CTX_ALT)["a"])
        self.assertGreater(agent.predict(CTX), 0.5)
        self.assertGreater(agent.predict(CTX_ALT), 0.3)

    def test_calibration_penalizes_overconfident_member(self):
        agent = self.make_custom(
            {"over": const(2.0), "cal": const(0.85)},
            calibration_fit_every=100_000)  # niente ricalibrazione automatica
        for i in range(100):  # positivo il 70% delle volte
            agent.update(CTX, 1.0 if i % 10 < 7 else -1.0)
        members = agent.calibration()["members"]
        self.assertGreater(members["over"]["ece"], 0.1)   # dice ~88%
        self.assertLess(members["cal"]["ece"], 0.02)      # dice ~70%
        self.assertGreater(agent.weights(CTX)["cal"],
                           agent.weights(CTX)["over"])
        ece_before = members["over"]["ece"]
        fit = agent.fit_calibration()
        self.assertGreater(fit["members"]["over"], 1.5)   # T ammorbidisce
        self.assertLess(agent.calibration()["members"]["over"]["ece"],
                        ece_before)

    def test_prior_weights_and_sample_member_determinism(self):
        agent = self.make_custom({"a": const(0.0), "b": const(0.0)},
                                 prior_weights={"a": 3.0, "b": 1.0})
        self.assertGreater(agent.weights(CTX)["a"], 0.7)

        def sequence():
            twin = self.make_custom({"a": const(0.5), "b": const(-0.5)},
                                    seed=11)
            twin.update(CTX, 1.0)
            return [twin.sample_member(CTX) for _ in range(10)]

        self.assertEqual(sequence(), sequence())


@unittest.skipUnless(HAS_NUMPY, "numpy assente: DQN/PPO in fallback")
class TestRealMembersIntegration(HybridTestCase):
    def test_all_members_present_and_scales(self):
        agent = self.make()
        self.assertEqual(list(agent.members), ["tabular", "dqn", "ppo"])
        self.assertFalse(agent.fallback)
        self.assertEqual(agent.unavailable, {})
        raw = agent.raw_member_predictions(STATE, FV)
        self.assertLessEqual(abs(raw["ppo"]), 0.3)        # aggiustamento
        normalized = agent.member_predictions(STATE, FV)
        self.assertAlmostEqual(
            normalized["ppo"],
            normalize_prediction("ppo", raw["ppo"]))
        self.assertTrue(all(abs(v) <= 2.5 for v in normalized.values()))
        self.assertAlmostEqual(sum(agent.weights(STATE, FV).values()), 1.0)
        self.assertLessEqual(abs(agent.bonus(STATE, FV)), 0.2)
        self.assertTrue(0.0 < agent.confidence(STATE, FV) < 1.0)
        self.assertTrue(math.isfinite(agent.predict_features(FV)))

    def test_update_propagates_to_every_member(self):
        agent = self.make()
        report = None
        for _ in range(16):
            report = agent.update(STATE, event="like", features=FV)
        self.assertEqual(report["propagated"],
                         {"tabular": True, "dqn": True, "ppo": True})
        self.assertEqual(report["propagation_errors"], {})
        self.assertAlmostEqual(report["reward"], 1.2)
        for name in ("tabular", "dqn", "ppo"):
            self.assertEqual(agent.members[name].total_feedback, 16, name)
        self.assertGreater(agent.members["ppo"].updates, 0)   # rollout 8
        self.assertGreater(agent.members["dqn"].train_steps, 0)
        self.assertEqual(agent.total_feedback, 16)
        self.assertAlmostEqual(sum(report["weights"].values()), 1.0)
        json.dumps(report)  # report serializzabile
        # Interfaccia DRL: update_features ritorna la reward modellata.
        self.assertAlmostEqual(
            agent.update_features(FV, event="like", state=STATE), 1.2)
        flush = agent.flush()
        self.assertIsNotNone(flush["ppo_loss"])

    def test_learning_moves_prediction_up_after_likes(self):
        agent = self.make()
        before = agent.predict(STATE, FV)
        for _ in range(30):
            agent.update(STATE, event="like", features=FV)
        after = agent.predict(STATE, FV)
        self.assertGreater(after, before)
        self.assertGreater(after, 0.2)
        self.assertGreater(agent.confidence(STATE, FV), 0.5)

    def test_explain_and_stats_are_complete_and_serializable(self):
        agent = self.make()
        for i in range(12):
            agent.update(STATE, event="like" if i % 3 else "skip",
                         features=FV)
        info = agent.explain(STATE, FV)
        self.assertAlmostEqual(
            sum(m["contribution"] for m in info["members"]),
            info["prediction"], places=6)
        self.assertEqual({m["name"] for m in info["members"]},
                         {"tabular", "dqn", "ppo"})
        self.assertTrue(info["reasons"])
        self.assertIn("ensemble", info)
        self.assertGreaterEqual(info["effective_members"], 1.0)
        self.assertLessEqual(info["effective_members"], 3.0)
        text = agent.explain_text(STATE, FV)
        self.assertIn("predizione ibrida", text)
        self.assertIn("dqn", text)
        stats = agent.stats()
        self.assertEqual(stats["feedback_totali"], 12)
        self.assertEqual(stats["membri_attivi"],
                         ["tabular", "dqn", "ppo"])
        for name in ("tabular", "dqn", "ppo"):
            self.assertIn("agent", stats["members"][name])
            self.assertIn("calibration", stats["members"][name])
        self.assertAlmostEqual(sum(stats["weights"].values()), 1.0)
        json.dumps(stats)
        json.dumps(info)

    def test_score_candidates_orders_by_prediction(self):
        agent = self.make()
        for _ in range(20):
            agent.update(STATE, event="favorite", features=FV)
        bad_state = bucketize(0.1, 10, 30, "youtube")
        bad_fv = extract_features(text_score=0.1, views=10, duration=30)
        for _ in range(20):
            agent.update(bad_state, event="dislike", features=bad_fv)
        rows = agent.score_candidates([
            {"id": "bad", "state": bad_state, "features": bad_fv},
            {"id": "good", "state": STATE, "features": FV},
        ])
        self.assertEqual(rows[0]["id"], "good")
        self.assertGreater(rows[0]["score"], rows[1]["score"])
        self.assertIn("explanation", rows[0])
        self.assertAlmostEqual(sum(rows[0]["weights"].values()), 1.0)

    def test_channel_adjustment_delegates_to_tabular(self):
        agent = self.make()
        self.assertEqual(agent.channel_adjustment("CanaleX"), 0.0)
        agent.members["tabular"].block_channel("CanaleX")
        self.assertEqual(agent.channel_adjustment("canalex"), -0.5)

    def test_deterministic_same_seed_same_sequence(self):
        def run(name):
            agent = self.make(name, seed=11)
            for i in range(24):
                agent.update(STATE,
                             event="like" if i % 3 else "skip",
                             features=FV)
            agent.flush()
            return (agent.predict(STATE, FV), agent.weights(STATE, FV),
                    agent.member_predictions(STATE, FV),
                    agent.stats()["external_regret"])

        first, second = run("det1"), run("det2")
        self.assertEqual(first[0], second[0])
        self.assertEqual(first[1], second[1])
        self.assertEqual(first[2], second[2])
        self.assertEqual(first[3], second[3])

    def test_factory(self):
        agent = make_hybrid_agent(
            profile="test-hybrid", seed=5,
            state_dir=Path(self.tmp.name) / "factory")
        self.assertIsInstance(agent, HybridAgent)
        self.assertIn("tabular", agent.members)


class TestFallback(HybridTestCase):
    def test_force_fallback_keeps_tabular_and_ensemble(self):
        agent = self.make(force_fallback=True)
        self.assertEqual(list(agent.members), ["tabular"])
        self.assertTrue(agent.fallback)
        self.assertEqual(set(agent.unavailable), {"dqn", "ppo"})
        self.assertEqual(agent.weights(STATE, FV), {"tabular": 1.0})
        report = agent.update(STATE, event="like", features=FV)
        self.assertEqual(report["propagated"], {"tabular": True})
        self.assertTrue(math.isfinite(agent.predict(STATE, FV)))
        info = agent.explain(STATE, FV)
        self.assertTrue(any("non disponibile" in r
                            for r in info["reasons"]))
        stats = agent.stats()
        self.assertTrue(stats["fallback"])
        self.assertEqual(set(stats["unavailable"]), {"dqn", "ppo"})
        json.dumps(stats)

    def test_missing_numpy_degrades_with_reason(self):
        original = drl.np
        drl.np = None
        try:
            agent = self.make()
        finally:
            drl.np = original
        self.assertFalse(agent.numpy_available)
        self.assertTrue(agent.fallback)
        self.assertIn("numpy non disponibile", agent.unavailable["dqn"])
        self.assertEqual(list(agent.members), ["tabular"])
        agent.update(STATE, event="like", features=FV)
        self.assertTrue(math.isfinite(agent.predict(STATE, FV)))

    def test_disabled_members_are_not_unavailable(self):
        agent = self.make(enable_ppo=False)
        self.assertIn("ppo", agent.disabled)
        self.assertNotIn("ppo", agent.unavailable)
        self.assertNotIn("ppo", agent.members)


class TestCustomMemberLearning(HybridTestCase):
    def test_extra_member_receives_feedback(self):
        class Learner:
            def __init__(self):
                self.seen = []

            def predict(self, state, features):
                return 0.25

            def update_features(self, features, event=None, reward=None):
                self.seen.append((event, reward))

        learner = Learner()
        agent = self.make_custom({"learner": learner, "fixed": const(0.0)})
        agent.update(CTX, event="like", features=FV)
        self.assertEqual(learner.seen, [("like", 1.2)])
        # propagate=False: meta impara, membri no.
        agent.update(CTX, event="like", features=FV, propagate=False)
        self.assertEqual(len(learner.seen), 1)
        self.assertEqual(agent.total_feedback, 2)


@unittest.skipUnless(HAS_NUMPY, "numpy assente: DQN/PPO in fallback")
class TestPersistence(HybridTestCase):
    def _trained(self, name="src", seed=7, updates=20):
        agent = self.make(name, seed=seed)
        for i in range(updates):
            agent.update(STATE, event="like" if i % 4 else "skip",
                         features=FV)
        return agent

    def test_state_files_isolated_in_state_dir(self):
        agent = self._trained("iso", updates=3)
        names = {p.name for p in agent.state_dir.iterdir()}
        self.assertEqual(names, {"test-hybrid.json",
                                 "test-hybrid.dqn.json",
                                 "test-hybrid.ppo.json",
                                 "test-hybrid.hybrid.json"})

    def test_save_load_restores_meta_state(self):
        agent = self._trained("meta")
        weights = agent.weights(STATE, FV)
        clone = self.make("meta")  # stesso state_dir: load automatico
        self.assertEqual(clone.total_feedback, agent.total_feedback)
        for name, weight in weights.items():
            self.assertAlmostEqual(clone.weights(STATE, FV)[name], weight)
        self.assertAlmostEqual(clone.predict(STATE, FV),
                               agent.predict(STATE, FV))

    def test_export_import_restores_members_and_meta(self):
        agent = self._trained("export-src")
        path = Path(self.tmp.name) / "export.json"
        exported = agent.export_state(path)
        self.assertEqual(exported["feedback"], 20)
        self.assertEqual(len(exported["checksum"]), 64)
        clone = self.make("export-dst", seed=99)  # seed diverso: conta lo stato
        self.assertNotAlmostEqual(clone.predict(STATE, FV),
                                  agent.predict(STATE, FV), places=3)
        result = clone.import_state(path)
        self.assertEqual(set(result["restored_members"]),
                         {"tabular", "dqn", "ppo"})
        self.assertEqual(clone.total_feedback, 20)
        self.assertAlmostEqual(clone.predict(STATE, FV),
                               agent.predict(STATE, FV), places=9)
        for name, weight in agent.weights(STATE, FV).items():
            self.assertAlmostEqual(clone.weights(STATE, FV)[name], weight,
                                   places=9)

    def test_checksum_tampering_is_rejected(self):
        agent = self._trained("tamper", updates=5)
        path = Path(self.tmp.name) / "tampered.json"
        agent.export_state(path)
        doc = json.loads(path.read_text(encoding="utf-8"))
        doc["state"]["total_feedback"] = 9999  # checksum non ricalcolato
        path.write_text(json.dumps(doc), encoding="utf-8")
        clone = self.make("tamper-dst")
        with self.assertRaises(ValueError):
            clone.import_state(path)
        self.assertFalse(clone.load(path))
        self.assertEqual(clone.total_feedback, 0)

    def test_load_missing_or_corrupt_returns_false(self):
        agent = self.make("corrupt", load_state=False)
        self.assertFalse(agent.load(Path(self.tmp.name) / "assente.json"))
        broken = Path(self.tmp.name) / "broken.json"
        broken.write_text("{non json", encoding="utf-8")
        self.assertFalse(agent.load(broken))

    def test_reset_meta_keeps_members(self):
        agent = self._trained("reset", updates=10)
        member_feedback = agent.members["tabular"].total_feedback
        agent.reset_meta()
        self.assertEqual(agent.total_feedback, 0)
        self.assertEqual(agent.members["tabular"].total_feedback,
                         member_feedback)
        self.assertAlmostEqual(sum(agent.weights(STATE, FV).values()), 1.0)


if __name__ == "__main__":
    unittest.main()
