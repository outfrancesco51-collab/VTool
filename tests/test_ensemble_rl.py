"""Test ensemble RL / meta-learning / calibrazione (offline, deterministici)."""
import json
import math
import random
import statistics
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vtool.ensemble_rl import (
    BetaPosterior, EnsembleRL, IsotonicCalibrator, MetaLRAdapter,
    RegretTracker, RewardShaper, WelfordStats, brier_score,
    calibration_report, cumulative_regret, diminishing_reward, entropy,
    expected_calibration_error, fit_temperature, log_loss, log_softmax,
    novelty_bonus, potential_based_shaping, potential_from_features,
    pseudo_regret, sigmoid, softmax, ucb_bonus, ucb_regret_bound,
    ucb_score, wrap_bandit,
)
from vtool.rl import ContextualBandit, bucketize, extract_features

CTX = "match:alto|pop:alta|dur:media|youtube"


def const(value):
    return lambda state, features: value


class TestWelford(unittest.TestCase):
    def test_matches_statistics(self):
        data = [3.1, -1.4, 2.7, 2.7, 9.0, 0.5]
        w = WelfordStats()
        for x in data:
            w.update(x)
        self.assertAlmostEqual(w.mean, statistics.fmean(data))
        self.assertAlmostEqual(w.variance, statistics.pvariance(data))
        self.assertAlmostEqual(w.sample_variance, statistics.variance(data))
        lo, hi = w.ci95()
        self.assertLess(lo, w.mean)
        self.assertGreater(hi, w.mean)

    def test_large_offset_stability(self):
        # Somma di quadrati grezza perderebbe la varianza con offset 1e9.
        w = WelfordStats()
        for x in (1e9 + 1, 1e9 + 2, 1e9 + 3):
            w.update(x)
        self.assertAlmostEqual(w.mean, 1e9 + 2)
        self.assertAlmostEqual(w.variance, 2.0 / 3.0, places=6)

    def test_merge_equals_single_pass(self):
        data = [float(i * i % 7) - 3 for i in range(50)]
        left, right, whole = WelfordStats(), WelfordStats(), WelfordStats()
        for x in data[:20]:
            left.update(x)
        for x in data[20:]:
            right.update(x)
        for x in data:
            whole.update(x)
        merged = left.merge(right)
        self.assertEqual(merged.n, whole.n)
        self.assertAlmostEqual(merged.mean, whole.mean)
        self.assertAlmostEqual(merged.variance, whole.variance)
        self.assertEqual(WelfordStats().merge(whole).n, whole.n)

    def test_empty_and_zscore(self):
        w = WelfordStats()
        self.assertEqual((w.variance, w.zscore(5.0)), (0.0, 0.0))
        for x in (0.0, 2.0):
            w.update(x)
        self.assertAlmostEqual(w.zscore(2.0), 1.0)


class TestSoftmaxBetaUcb(unittest.TestCase):
    def test_softmax_sums_and_temperature(self):
        probs = softmax([1.0, 2.0, 3.0])
        self.assertAlmostEqual(sum(probs), 1.0)
        self.assertGreater(probs[2], probs[1])
        hot = softmax([1.0, 2.0, 3.0], temperature=100.0)
        self.assertAlmostEqual(hot[0], 1.0 / 3.0, delta=0.01)
        cold = softmax([1.0, 2.0, 3.0], temperature=0.01)
        self.assertGreater(cold[2], 0.999)
        self.assertEqual(softmax([]), [])

    def test_softmax_shift_invariance_and_log(self):
        base = softmax([1.0, 2.0, 3.0])
        shifted = softmax([1001.0, 1002.0, 1003.0])
        for a, b in zip(base, shifted):
            self.assertAlmostEqual(a, b)
        for log_p, p in zip(log_softmax([1.0, 2.0, 3.0]), base):
            self.assertAlmostEqual(math.exp(log_p), p)
        self.assertAlmostEqual(entropy([0.5, 0.5]), math.log(2))
        self.assertEqual(entropy([1.0, 0.0]), 0.0)

    def test_sigmoid_extremes(self):
        self.assertAlmostEqual(sigmoid(0.0), 0.5)
        self.assertEqual(sigmoid(10000.0), 1.0)
        self.assertEqual(sigmoid(-10000.0), 0.0)

    def test_beta_posterior_updates(self):
        beta = BetaPosterior()
        self.assertAlmostEqual(beta.mean, 0.5)
        var_before = beta.variance
        for _ in range(20):
            beta.update(2.0)
        self.assertGreater(beta.mean, 0.85)
        self.assertLess(beta.variance, var_before)
        lo, hi = beta.ci95()
        self.assertLessEqual(lo, beta.mean)
        self.assertGreaterEqual(hi, beta.mean)
        bad = BetaPosterior()
        for _ in range(20):
            bad.update(-2.0)
        self.assertLess(bad.mean, 0.15)

    def test_thompson_deterministic_and_concentrated(self):
        beta = BetaPosterior(alpha=51.0, beta=2.0)
        rng_a, rng_b = random.Random(7), random.Random(7)
        samples_a = [beta.sample(rng_a) for _ in range(50)]
        samples_b = [beta.sample(rng_b) for _ in range(50)]
        self.assertEqual(samples_a, samples_b)
        self.assertTrue(all(0.0 <= s <= 1.0 for s in samples_a))
        self.assertGreater(statistics.fmean(samples_a), 0.9)

    def test_ucb_bonus_decays_with_pulls(self):
        self.assertEqual(ucb_bonus(0, 100), math.inf)
        self.assertEqual(ucb_score(0.5, 0, 100), math.inf)
        self.assertGreater(ucb_bonus(1, 100), ucb_bonus(10, 100))
        self.assertGreater(ucb_bonus(10, 1000), ucb_bonus(10, 100))
        self.assertAlmostEqual(
            ucb_bonus(10, 100, c=1.0), math.sqrt(math.log(100) / 10))
        self.assertEqual(ucb_bonus(5, 1), 0.0)


class TestRewardShaping(unittest.TestCase):
    def test_potential_shaping_telescopes(self):
        gamma, phis = 0.9, [0.2, 0.5, -0.1, 0.8]
        total = sum(gamma ** t * potential_based_shaping(
            phis[t], phis[t + 1], gamma) for t in range(3))
        self.assertAlmostEqual(total, -phis[0] + gamma ** 3 * phis[3])

    def test_novelty_and_diminishing(self):
        self.assertGreater(novelty_bonus(0, 0.3), novelty_bonus(8, 0.3))
        self.assertAlmostEqual(novelty_bonus(3, 0.4), 0.2)
        self.assertEqual(diminishing_reward(-2.0, "sqrt"),
                         -math.sqrt(2.0))
        self.assertLess(abs(diminishing_reward(3.0, "log1p")), 3.0)
        self.assertAlmostEqual(diminishing_reward(3.0, "tanh"),
                               math.tanh(3.0))
        with self.assertRaises(ValueError):
            diminishing_reward(1.0, "cubica")

    def test_potential_from_features(self):
        good = extract_features(text_score=1.0, channel_score=1.0,
                                views=1_000_000, duration=600,
                                vision_signal=1.0)
        bad = extract_features(text_score=0.0, channel_score=0.0,
                               views=0, duration=30)
        self.assertGreater(potential_from_features(good), 0.3)
        self.assertLess(potential_from_features(bad), 0.0)
        self.assertEqual(potential_from_features(None), 0.0)

    def test_shaper_breakdown_and_clip(self):
        shaper = RewardShaper(gamma=1.0, novelty_coef=0.2, clip=1.0)
        out = shaper.shape(5.0, phi=0.0, phi_next=0.5, context_count=0)
        self.assertAlmostEqual(out.components["potential"], 0.5)
        self.assertAlmostEqual(out.components["novelty"], 0.2)
        self.assertAlmostEqual(out.components["raw"], 5.7)
        self.assertEqual(out.total, 1.0)
        self.assertEqual(float(out), 1.0)

    def test_shaper_normalization_uses_past_stats(self):
        shaper = RewardShaper(normalize=True)
        for reward in (0.0, 2.0, 0.0, 2.0):
            shaper.shape(reward)
        out = shaper.shape(3.0)  # media passata 1, std 1 -> z = 2
        self.assertAlmostEqual(out.components["normalized"], 2.0)


class TestCalibration(unittest.TestCase):
    def test_brier_and_log_loss_known_values(self):
        self.assertEqual(brier_score([1.0, 0.0], [1, 0]), 0.0)
        self.assertAlmostEqual(brier_score([0.5, 0.5], [1, 0]), 0.25)
        self.assertAlmostEqual(log_loss([0.5, 0.5], [1, 0]), math.log(2))
        with self.assertRaises(ValueError):
            brier_score([], [])

    def test_ece_perfect_and_miscalibrated(self):
        self.assertAlmostEqual(
            expected_calibration_error([0.9] * 10, [1] * 9 + [0]), 0.0)
        # Dice 90% ma succede sempre: gap 0.1.
        self.assertAlmostEqual(
            expected_calibration_error([0.9] * 10, [1] * 10), 0.1)
        report = calibration_report([0.9, 0.1], [1, 0])
        self.assertEqual(report["n"], 2)
        self.assertGreater(report["brier_skill"], 0.9)
        self.assertEqual(len(report["bins"]), 2)

    def test_temperature_scaling_direction(self):
        # Overconfident: logit +-3 ma accuratezza solo 70% -> T > 1.
        logits = [3.0] * 50 + [-3.0] * 50
        outcomes = [1] * 35 + [0] * 15 + [1] * 15 + [0] * 35
        temp = fit_temperature(logits, outcomes)
        self.assertGreater(temp, 1.5)
        before = log_loss([sigmoid(z) for z in logits], outcomes)
        after = log_loss([sigmoid(z / temp) for z in logits], outcomes)
        self.assertLess(after, before)
        # Underconfident: logit piccoli, esiti deterministici -> T < 1.
        logits2 = [0.2] * 50 + [-0.2] * 50
        outcomes2 = [1] * 50 + [0] * 50
        self.assertLess(fit_temperature(logits2, outcomes2), 0.5)

    def test_isotonic_pava_monotone(self):
        iso = IsotonicCalibrator().fit(
            [0.1, 0.2, 0.3, 0.4, 0.5], [0, 1, 0, 1, 1])
        values = [iso.predict(x) for x in (0.05, 0.2, 0.3, 0.45, 0.9)]
        self.assertEqual(values, sorted(values))
        self.assertAlmostEqual(iso.predict(0.25), 0.5)  # blocco PAVA
        self.assertAlmostEqual(iso.predict(0.9), 1.0)
        clone = IsotonicCalibrator.from_dict(iso.to_dict())
        self.assertEqual(clone.predict(0.3), iso.predict(0.3))


class TestRegret(unittest.TestCase):
    def test_cumulative_and_pseudo(self):
        self.assertEqual(cumulative_regret([1.0, 0.5, 1.0], 1.0),
                         [0.0, 0.5, 0.5])
        # mu* = 1: 10 pull sul braccio 0.8 costano 2 di pseudo-regret.
        self.assertAlmostEqual(pseudo_regret([1.0, 0.8], [5, 10]), 2.0)
        self.assertEqual(pseudo_regret([], []), 0.0)

    def test_ucb_bound(self):
        self.assertEqual(ucb_regret_bound([0.5], 1), 0.0)
        self.assertAlmostEqual(ucb_regret_bound([0.5, 0.0], 100),
                               8 * math.log(100) / 0.5)
        self.assertGreater(ucb_regret_bound([0.1], 100),
                           ucb_regret_bound([0.5], 100))

    def test_tracker(self):
        tracker = RegretTracker()
        tracker.update(0.5, 1.0)
        tracker.update(1.0, 1.0)
        self.assertAlmostEqual(tracker.cumulative, 0.5)
        self.assertAlmostEqual(tracker.average, 0.25)
        clone = RegretTracker.from_dict(tracker.to_dict())
        self.assertEqual(clone.summary(), tracker.summary())


class TestMetaLR(unittest.TestCase):
    def test_consistent_errors_raise_lr_alternating_lower_it(self):
        consistent = MetaLRAdapter()
        for _ in range(30):
            consistent.update(CTX, 1.0)
        alternating = MetaLRAdapter()
        for i in range(30):
            alternating.update(CTX, 1.0 if i % 2 else -1.0)
        self.assertGreater(consistent.lr(CTX), consistent.base_lr)
        self.assertLess(alternating.lr(CTX), alternating.base_lr)
        self.assertGreater(consistent.lr(CTX), alternating.lr(CTX))

    def test_lr_bounded_and_unseen_is_base(self):
        meta = MetaLRAdapter()
        self.assertEqual(meta.lr("mai|visto|qui|web"), meta.base_lr)
        for _ in range(500):
            meta.update(CTX, 3.0)
        self.assertLessEqual(meta.lr(CTX), meta.lr_max)
        self.assertGreaterEqual(meta.lr(CTX), meta.lr_min)

    def test_hierarchical_inheritance(self):
        meta = MetaLRAdapter()
        for _ in range(40):
            meta.update(CTX, 1.0)
        trained = meta.lr(CTX)
        sibling = meta.lr("match:alto|pop:bassa|dur:short|youtube")
        unrelated = meta.lr("match:basso|pop:bassa|dur:short|archive")
        # Fratello (stessa piattaforma+match) eredita piu dell'estraneo,
        # ma meno del contesto allenato direttamente.
        self.assertGreater(trained, sibling)
        self.assertGreater(sibling, unrelated)
        self.assertGreater(unrelated, meta.base_lr)  # livello globale

    def test_context_keys_and_roundtrip(self):
        keys = MetaLRAdapter.context_keys(CTX)
        self.assertEqual(keys[0], "*")
        self.assertIn("platform:youtube", keys)
        meta = MetaLRAdapter()
        for _ in range(10):
            meta.update(CTX, 0.7)
        clone = MetaLRAdapter.from_dict(meta.to_dict())
        self.assertAlmostEqual(clone.lr(CTX), meta.lr(CTX))
        self.assertEqual(clone.explain(CTX)["levels"][-1]["n"], 10)


class TestEnsembleWeights(unittest.TestCase):
    def test_hedge_shifts_to_better_member(self):
        ens = EnsembleRL({"good": const(1.0), "bad": const(-1.0)})
        self.assertAlmostEqual(ens.weights()["good"], 0.5)
        for _ in range(15):
            ens.update(CTX, 1.0)
        self.assertGreater(ens.weights()["good"], 0.95)
        self.assertGreater(ens.predict(CTX), 0.9)
        self.assertAlmostEqual(sum(ens.weights().values()), 1.0)

    def test_prior_weights(self):
        ens = EnsembleRL({"a": const(0.0), "b": const(0.0)},
                         prior_weights={"a": 3.0, "b": 1.0})
        self.assertAlmostEqual(ens.weights()["a"], 0.75)

    def test_all_modes_produce_distributions(self):
        ens = EnsembleRL({"good": const(1.0), "bad": const(-1.0)},
                         seed=3)
        for _ in range(10):
            ens.update(CTX, 1.0)
        for mode in EnsembleRL.MODES:
            weights = ens.weights(mode)
            self.assertAlmostEqual(sum(weights.values()), 1.0, msg=mode)
            self.assertTrue(all(0.0 <= w <= 1.0 for w in weights.values()))
        self.assertEqual(ens.weights("greedy")["good"], 1.0)
        self.assertGreater(ens.weights("softmax")["good"], 0.9)
        with self.assertRaises(ValueError):
            ens.weights("magia")

    def test_thompson_weights_deterministic_by_seed(self):
        def sequence():
            ens = EnsembleRL({"a": const(0.5), "b": const(-0.5)},
                             mode="thompson", seed=11)
            ens.update(CTX, 1.0)
            return [ens.weights()["a"] for _ in range(5)]
        self.assertEqual(sequence(), sequence())

    def test_external_regret_sublinear(self):
        ens = EnsembleRL({"up": const(1.0), "down": const(-1.0)})
        for i in range(200):
            ens.update(CTX, 1.0 if i % 2 == 0 else -1.0)
        # Hedge: regret medio -> 0, molto sotto il regret lineare.
        self.assertLess(abs(ens.external_regret()) / 200, 0.1)
        self.assertLess(ens.stats()["average_external_regret"], 0.1)

    def test_validation_and_nonfinite_member(self):
        with self.assertRaises(ValueError):
            EnsembleRL({})
        with self.assertRaises(ValueError):
            EnsembleRL({"a": const(0.0)}, mode="nope")
        ens = EnsembleRL({"nan": const(float("nan")), "ok": const(0.5)})
        self.assertTrue(math.isfinite(ens.predict(CTX)))

    def test_predict_features_member(self):
        class DrlLike:
            def predict_features(self, features):
                return 0.42
        ens = EnsembleRL({"drl": DrlLike()})
        self.assertAlmostEqual(ens.predict(CTX, [0.1] * 8), 0.42)
        self.assertLessEqual(abs(ens.bonus(CTX)), 0.2)


class TestExplainability(unittest.TestCase):
    def test_explain_contributions_sum_to_prediction(self):
        ens = EnsembleRL({"a": const(1.0), "b": const(-0.5),
                          "c": const(0.2)})
        for _ in range(5):
            ens.update(CTX, 0.8)
        info = ens.explain(CTX)
        self.assertAlmostEqual(
            sum(m["contribution"] for m in info["members"]),
            info["prediction"])
        self.assertGreater(info["disagreement_std"], 0)
        self.assertGreaterEqual(info["effective_members"], 1.0)
        self.assertLessEqual(info["effective_members"], 3.0)
        self.assertTrue(info["reasons"])
        text = ens.explain_text(CTX)
        self.assertIn("predizione", text)
        self.assertIn("meta lr", text)

    def test_disagreement_reduces_confidence(self):
        agreeing = EnsembleRL({"a": const(1.0), "b": const(1.0)})
        split = EnsembleRL({"a": const(2.5), "b": const(-0.5)})
        self.assertAlmostEqual(agreeing.predict(CTX), split.predict(CTX))
        self.assertGreater(agreeing.confidence(CTX), split.confidence(CTX))
        self.assertGreater(split.explain(CTX)["disagreement_std"], 1.0)


class TestArmsAndCandidates(unittest.TestCase):
    def setUp(self):
        self.ens = EnsembleRL({"a": const(0.0)}, seed=5)
        for _ in range(30):
            self.ens.update_arm("buono", 1.5)
            self.ens.update_arm("cattivo", -1.5)

    def test_arm_stats(self):
        stats = self.ens.arm_stats("buono")
        self.assertEqual(stats["pulls"], 30)
        self.assertAlmostEqual(stats["mean_reward"], 1.5)
        self.assertGreater(stats["beta_mean"], 0.8)
        self.assertIsNone(self.ens.arm_stats("nuovo")["ucb"])

    def test_choose_arm_strategies(self):
        self.assertEqual(
            self.ens.choose_arm(["buono", "cattivo"], "greedy")["arm"],
            "buono")
        # UCB esplora prima il braccio mai provato.
        self.assertEqual(
            self.ens.choose_arm(["buono", "nuovo"], "ucb")["arm"], "nuovo")
        picks = [self.ens.choose_arm(["buono", "cattivo"],
                                     "thompson")["arm"]
                 for _ in range(100)]
        self.assertGreater(picks.count("buono"), 90)
        out = self.ens.choose_arm(["buono", "cattivo"], "softmax",
                                  temperature=0.5)
        self.assertAlmostEqual(sum(out["probabilities"].values()), 1.0)
        self.assertGreater(out["probabilities"]["buono"], 0.99)
        with self.assertRaises(ValueError):
            self.ens.choose_arm([], "ucb")
        with self.assertRaises(ValueError):
            self.ens.choose_arm(["buono"], "dadi")

    def test_score_candidates_exploration(self):
        ens = EnsembleRL({"a": const(0.5)})
        seen = bucketize(0.9, 1000, 300, "youtube")
        for _ in range(20):
            ens.update(seen, 0.5)
        rows = ens.score_candidates([
            {"id": "seen", "state": seen},
            {"id": "unseen", "state": "match:basso|pop:bassa|dur:short|web"},
        ])
        by_id = {r["id"]: r for r in rows}
        self.assertGreater(by_id["unseen"]["exploration_bonus"],
                           by_id["seen"]["exploration_bonus"])
        self.assertIn("explanation", rows[0])
        self.assertGreaterEqual(rows[0]["score"], rows[1]["score"])


class TestBanditIntegration(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.bandit = ContextualBandit(
            state_path=Path(self.tmp.name) / "rl.json")

    def tearDown(self):
        self.tmp.cleanup()

    def test_wrap_and_propagate(self):
        ens = wrap_bandit(self.bandit, {"fisso": const(0.0)})
        state = bucketize(0.9, 100_000, 300, "youtube")
        fv = extract_features(text_score=0.9, views=100_000, duration=300)
        out = ens.update(state, event="like", features=fv, propagate=True)
        self.assertAlmostEqual(out["base_reward"], 1.2)  # EVENT_REWARDS
        self.assertGreater(self.bandit.q[state], 0.1)    # bandit allenato
        self.assertEqual(self.bandit.total_feedback, 1)
        self.assertTrue(math.isfinite(ens.bonus(state, fv)))

    def test_no_propagate_leaves_bandit_untouched(self):
        ens = wrap_bandit(self.bandit)
        ens.update(CTX, 1.0)
        self.assertEqual(self.bandit.total_feedback, 0)
        self.assertEqual(ens.total_feedback, 1)

    def test_update_report_and_regret(self):
        ens = wrap_bandit(self.bandit, {"fisso": const(0.0)})
        out = ens.update(CTX, 1.0, optimal_reward=1.4)
        for key in ("reward", "shaping", "member_losses", "weights",
                    "meta_lr", "external_regret"):
            self.assertIn(key, out)
        self.assertAlmostEqual(ens.regret.cumulative, 0.4)
        self.assertIn("calibration", ens.stats())


class TestEnsembleCalibrationPersistence(unittest.TestCase):
    def test_fit_calibration_improves_ece(self):
        ens = EnsembleRL({"over": const(2.0)})  # dice ~88% positivo
        for i in range(100):
            ens.update(CTX, 1.0 if i % 10 < 7 else -1.0)  # vero: 70%
        before = ens.calibration()
        self.assertEqual(before["n"], 100)
        temp = ens.fit_calibration()
        self.assertGreater(temp, 1.0)
        self.assertLess(ens.calibration()["ece"], before["ece"])

    def test_persistence_roundtrip_with_rng(self):
        members = {"a": const(0.5), "b": const(-0.5)}
        ens = EnsembleRL(members, mode="thompson", seed=9)
        for i in range(10):
            ens.update(CTX, 1.0 if i % 3 else -1.0)
            ens.update_arm("braccio", 0.5)
        clone = EnsembleRL.from_dict(members, ens.to_dict())
        self.assertEqual(clone.weights("hedge"), ens.weights("hedge"))
        self.assertEqual(clone.total_feedback, ens.total_feedback)
        self.assertEqual(clone.arm_stats("braccio")["pulls"], 10)
        # Stato RNG serializzato: stessa sequenza Thompson dopo il load.
        self.assertEqual([clone.weights()["a"] for _ in range(3)],
                         [ens.weights()["a"] for _ in range(3)])
        json.dumps(ens.to_dict())  # tutto JSON-serializzabile

    def test_save_load_file(self):
        members = {"a": const(0.5)}
        ens = EnsembleRL(members)
        ens.update(CTX, 1.0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ensemble.json"
            ens.save(path)
            loaded = EnsembleRL.load(members, path)
        self.assertEqual(loaded.total_feedback, 1)
        self.assertAlmostEqual(loaded.predict(CTX), ens.predict(CTX))


if __name__ == "__main__":
    unittest.main()
