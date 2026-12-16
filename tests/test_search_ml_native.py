"""Test ricerca ML offline: scoring v2, search_ai multi-provider,
ml_ranker pure-Python e coerenza con il core nativo C++ (header).

Nessuna rete, nessuna chiave: tutto deterministico. La compilazione
C++ vera si attiva con VTOOL_NATIVE_TEST=1 (lenta, fuori dal default).
"""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from vtool import ml_ranker, scoring, search_ai

DOCS = [
    {"title": "Gatto video divertente", "channel": "Pets",
     "url": "https://youtu.be/abc", "platform": "youtube",
     "views": 120000, "duration": 240,
     "description": "Video di gatti divertenti in alta definizione"},
    {"title": "Gatto video divertente HD",
     "channel": "Pets", "platform": "youtube", "views": 900,
     "duration": 240, "description": "Stesso video, altra copia",
     "url": "https://www.youtube.com/watch?v=abc&utm_source=x"},
    {"title": "Canzone live concerto", "channel": "MusicLive",
     "url": "https://example.com/live", "platform": "dailymotion",
     "views": 50000, "duration": 3600,
     "description": "Concerto live completo"},
    {"title": "Ricetta pasta pomodoro", "channel": "Cucina",
     "url": "https://example.com/pasta", "platform": "other",
     "views": 3000, "duration": 600,
     "description": "Pasta fresca con pomodoro e basilico"},
]


def fresh_docs():
    return [dict(d) for d in DOCS]


class TestExpansion(unittest.TestCase):
    def test_stem_and_ngrams(self):
        self.assertEqual(scoring.stem_lite("canzoni"), "canzon")
        self.assertEqual(scoring.stem_lite("re"), "re")
        self.assertTrue(scoring.char_ngrams("gatto", 3))

    def test_edit_distance_and_jaccard(self):
        self.assertEqual(scoring.edit_distance("vidoe", "video"), 2)
        self.assertEqual(scoring.edit_distance("gatto", "gatto"), 0)
        self.assertAlmostEqual(
            scoring.jaccard({"a", "b"}, {"b", "c"}), 1 / 3)

    def test_expand_synonyms_stems_intent(self):
        out = scoring.expand_query("canzone live hd")
        terms = {t["term"]: t for t in out["terms"]}
        self.assertEqual(terms["canzone"]["weight"], 1.0)
        self.assertIn("song", terms)
        self.assertTrue(out["intent"]["live"])
        self.assertTrue(out["intent"]["hd"])
        kinds = {v["kind"] for v in out["variants"]}
        self.assertIn("originale", kinds)
        self.assertIn("sinonimi", kinds)

    def test_expand_typo_correction(self):
        out = scoring.expand_query("gatto vidoe",
                                   vocabulary=["gatto", "video"])
        self.assertEqual(out["corrections"], {"vidoe": "video"})
        self.assertIn("corretta", {v["kind"] for v in out["variants"]})

    def test_detect_intent(self):
        intent = scoring.detect_intent("come fare un tutorial?")
        self.assertTrue(intent["tutorial"])
        self.assertTrue(intent["question"])

    def test_rocchio(self):
        out = scoring.rocchio_expand(
            "gatto", relevant=[DOCS[0]], non_relevant=[DOCS[3]])
        self.assertIn("gatto", out["term_weights"])
        self.assertTrue(out["expanded_query"])


class TestScoringSignals(unittest.TestCase):
    def test_bm25f_title_beats_description(self):
        scores = scoring.bm25f_scores("gatto video", DOCS)
        self.assertGreater(scores[0], scores[3])
        self.assertEqual(scores[3], 0.0)

    def test_tfidf_and_phrase(self):
        scores = scoring.tfidf_scores("gatto video", DOCS)
        self.assertGreater(scores[0], scores[3])
        self.assertEqual(scoring.phrase_score("gatto video", DOCS[0]), 1.0)
        self.assertLess(scoring.phrase_score("video gatto", DOCS[0]), 1.0)

    def test_embedding_v2_deterministic_and_fuzzy(self):
        a = scoring.hashing_embedding_v2("gatto video divertente")
        b = scoring.hashing_embedding_v2("gatto video divertente")
        self.assertEqual(a, b)
        self.assertAlmostEqual(scoring.cosine(a, a), 1.0, places=6)
        related = scoring.cosine(
            a, scoring.hashing_embedding_v2("video gatto"))
        unrelated = scoring.cosine(
            a, scoring.hashing_embedding_v2("ricetta pasta pomodoro"))
        self.assertGreater(related, unrelated)

    def test_fusion_consensus_wins(self):
        self.assertEqual(scoring.rrf_fuse([[1, 2], [2, 3]])[0][0], 2)
        self.assertEqual(
            scoring.comb_fuse([[(1, 10), (2, 5)], [(2, 8), (3, 1)]])[0][0],
            2)
        self.assertEqual(
            scoring.borda_fuse([[1, 2], [2, 1], [2, 3]])[0][0], 2)

    def test_canonical_url(self):
        self.assertEqual(
            scoring.canonical_url(
                "https://www.youtube.com/watch?v=abc&utm_source=x"),
            "youtube.com/watch?v=abc")
        self.assertEqual(scoring.canonical_url("https://youtu.be/abc"),
                         "youtube.com/watch?v=abc")
        self.assertEqual(scoring.canonical_url(""), "")

    def test_cluster_and_dedupe(self):
        clusters = scoring.cluster_results(DOCS)
        self.assertEqual(len(clusters), 3)
        self.assertEqual(clusters[0]["members"], [0, 1])
        kept, _ = scoring.dedupe_results(fresh_docs())
        self.assertEqual(len(kept), 3)
        self.assertEqual(kept[0]["duplicate_count"], 1)

    def test_mmr_diversifies(self):
        docs = [{"title": "gatto video", "description": "gatto"},
                {"title": "gatto video", "description": "gatto"},
                {"title": "ricetta pasta", "description": "pasta"}]
        order = scoring.mmr_rerank(docs, [0.9, 0.89, 0.5], lam=0.3)
        self.assertEqual(order[0], 0)
        self.assertEqual(order[1], 2)

    def test_simhash(self):
        self.assertEqual(
            scoring.hamming64(scoring.simhash64("gatto video"),
                              scoring.simhash64("gatto video")), 0)


class TestLtrBanditMetrics(unittest.TestCase):
    def test_ltr_features_contract(self):
        feats = scoring.ltr_features("gatto video", DOCS[0], DOCS)
        self.assertEqual(tuple(feats), scoring.LTR_FEATURE_NAMES)
        self.assertTrue(all(0.0 <= v <= 1.0 for v in feats.values()))
        vec = scoring.ltr_feature_vector("gatto video", DOCS[0], DOCS)
        self.assertEqual(len(vec), len(scoring.LTR_FEATURE_NAMES))

    def test_explain(self):
        out = scoring.explain_result("gatto video", DOCS[0], DOCS)
        self.assertGreater(out["score"], 0)
        self.assertIn("gatto", out["matched_terms"])
        self.assertTrue(out["reasons"])
        self.assertTrue(out["text"])

    def test_provider_weighter_learns(self):
        weighter = scoring.ProviderWeighter(["brave", "tavily"])
        self.assertEqual(weighter.ucb("mai-visto"), 1.0)
        for _ in range(20):
            weighter.update("brave", 1.0, latency_ms=200)
            weighter.update("tavily", 0.0, latency_ms=200)
        weights = weighter.weights()
        self.assertGreater(weights["brave"], weights["tavily"])
        self.assertAlmostEqual(sum(weights.values()), 1.0)
        self.assertEqual(weighter.ranking()[0], "brave")
        restored = scoring.ProviderWeighter.from_dict(weighter.to_dict())
        self.assertEqual(restored.ranking(), weighter.ranking())

    def test_linucb_learns_and_serializes(self):
        bandit = scoring.LinUCBBandit(3)
        bonus_before = bandit.score("a", [1, 0, 0])["bonus"]
        for _ in range(10):
            bandit.update("a", [1, 0, 0], 1.0)
        self.assertLess(bandit.score("a", [1, 0, 0])["bonus"], bonus_before)
        chosen = bandit.choose({"a": [1, 0, 0], "b": [0, 1, 0]})
        self.assertEqual(chosen["arm"], "a")
        restored = scoring.LinUCBBandit.from_dict(bandit.to_dict())
        self.assertEqual(restored.pulls["a"], 10)
        with self.assertRaises(ValueError):
            bandit.update("a", [1, 2], 1.0)

    def test_metrics(self):
        rels = [2, 0, 1]
        self.assertAlmostEqual(scoring.precision_at_k(rels, 2), 0.5)
        self.assertAlmostEqual(scoring.recall_at_k(rels, 3), 1.0)
        self.assertAlmostEqual(scoring.mrr(rels), 1.0)
        self.assertGreater(scoring.ndcg(rels), 0.9)
        self.assertEqual(scoring.ndcg([0, 0]), 0.0)
        report = scoring.evaluate_ranking(["a", "b", "c"],
                                          {"a": 2, "c": 1})
        self.assertEqual(report["relevant_total"], 2)

    def test_advanced_rank_pipeline(self):
        docs = fresh_docs()
        ranked = scoring.advanced_rank(docs, "gatto video")
        self.assertEqual(len(ranked), 3)  # duplicato fuso
        self.assertEqual(ranked[0]["title"], "Gatto video divertente")
        self.assertEqual(ranked[0]["duplicate_count"], 1)
        self.assertIn("explain", ranked[0]["score_breakdown"])
        self.assertGreaterEqual(ranked[0]["score"], ranked[-1]["score"])
        diversified = scoring.advanced_rank(
            fresh_docs(), "gatto video", diversify=0.7)
        self.assertEqual(len(diversified), 3)
        self.assertEqual(scoring.advanced_rank([], "x"), [])


class TestSearchAiMulti(unittest.TestCase):
    BY_PROVIDER = {
        "brave": [
            {"title": "Gatti video", "url": "https://youtu.be/abc",
             "snippet": "I gatti nei video sono divertenti e molto "
                        "popolari online ovunque."},
            {"title": "Pasta", "url": "https://example.com/pasta",
             "snippet": "Ricetta della pasta con pomodoro fresco e "
                        "basilico italiano."},
        ],
        "tavily": [
            {"title": "Gatti video HD",
             "url": "https://www.youtube.com/watch?v=abc&utm_source=z",
             "snippet": "Video di gatti divertenti in alta definizione "
                        "per tutti gli utenti."},
        ],
    }

    def test_plan_search(self):
        plan = search_ai.plan_search("come fare un tutorial di musica?")
        self.assertTrue(plan["intent"]["tutorial"])
        self.assertEqual(set(plan["per_provider"]), set(search_ai.AI_PROVIDERS))
        self.assertIn("local_rag", plan["configured_order"])

    def test_merge_sources_dedup_consensus(self):
        merged = search_ai.merge_sources(self.BY_PROVIDER)
        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[0]["found_in"], 2)
        self.assertEqual(set(merged[0]["providers"]), {"brave", "tavily"})

    def test_ai_search_ranked_offline(self):
        out = search_ai.ai_search_ranked("gatti video divertenti",
                                         self.BY_PROVIDER)
        self.assertTrue(out["ok"])
        self.assertEqual(out["merged_count"], 2)
        self.assertIn("[1]", out["citations"])
        self.assertTrue(out["answer"])  # sintesi estrattiva citata
        self.assertIn("[1]", out["answer"])
        self.assertTrue(out["sources"][0]["explain"])

    def test_extractive_answer_honest_when_empty(self):
        out = search_ai.extractive_answer(
            "gatto", [{"title": "x", "url": "u", "snippet": ""}])
        self.assertFalse(out["ok"])
        self.assertEqual(out["answer"], "")

    def test_cache_ttl_and_lru(self):
        now = [100.0]
        cache = search_ai.SearchCache(max_size=2, ttl_s=10,
                                      clock=lambda: now[0])
        cache.put("Gatto  Video", {"a": 1})
        self.assertEqual(cache.get("gatto video"), {"a": 1})
        now[0] = 200.0
        self.assertIsNone(cache.get("gatto video"))  # scaduta
        self.assertGreater(cache.stats()["misses"], 0)

    def test_provider_feedback_routing(self):
        feedback = search_ai.ProviderFeedback()
        for _ in range(10):
            feedback.record("brave", "click")
            feedback.record("tavily", "skip")
        routing = feedback.routing("notizie oggi")
        self.assertGreater(routing["weights"]["brave"],
                           routing["weights"]["tavily"])
        restored = search_ai.ProviderFeedback.from_dict(feedback.to_dict())
        self.assertEqual(restored.events, feedback.events)
        with self.assertRaises(ValueError):
            feedback.record("brave", "azione-inventata")


class TestMlRankerV2(unittest.TestCase):
    @staticmethod
    def examples(n=20):
        out = []
        for i in range(n):
            out.append({"query": "gatto video", "label": 1, "result": {
                "title": f"gatto video {i}", "url": f"u{i}",
                "platform": "youtube", "thumbnail": "x"}})
            out.append({"query": "gatto video", "label": 0, "result": {
                "title": f"ricetta pasta {i}", "url": f"v{i}",
                "platform": "other"}})
        return out

    def test_features_v2_shape(self):
        feats = ml_ranker.features_v2("gatto video", DOCS[0])
        self.assertEqual(len(feats), ml_ranker.DIM_V2)
        self.assertEqual(len(ml_ranker.FEATURE_NAMES_V2), ml_ranker.DIM_V2)

    def test_train_all_models_pure_python(self):
        for model in ("logistic", "pairwise", "boost"):
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "model.json")
                report = ml_ranker.train_ranker_v2(
                    self.examples(), path, model=model, epochs=60)
                self.assertTrue(report["backend"].startswith("pure-python"))
                self.assertGreater(report["auc"], 0.9)
                ranked = ml_ranker.rank_results_v2(
                    "gatto video",
                    [self.examples(1)[1]["result"],
                     self.examples(1)[0]["result"]],
                    path, explain=True)
                self.assertIn("gatto", ranked[0]["title"])
                self.assertTrue(ranked[0]["ml_explain"])

    def test_predict_without_model_uses_priors(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = os.path.join(tmp, "assente.json")
            scores = ml_ranker.predict_scores_v2(
                "gatto video", [DOCS[0], DOCS[3]], missing)
            self.assertGreater(scores[0], scores[1])

    def test_balance_and_cross_validate(self):
        balanced = ml_ranker.balance_examples(self.examples() * 2)
        self.assertLessEqual(len(balanced), len(self.examples()))
        report = ml_ranker.cross_validate(self.examples(), folds=4,
                                          epochs=40)
        self.assertGreater(report["mean_auc"], 0.9)

    def test_auc_logloss(self):
        self.assertEqual(ml_ranker.auc([1, 0], [0.9, 0.1]), 1.0)
        self.assertEqual(ml_ranker.auc([1, 1], [0.9, 0.1]), 0.5)
        self.assertLess(ml_ranker.logloss([1, 0], [0.9, 0.1]),
                        ml_ranker.logloss([1, 0], [0.1, 0.9]))


class TestNativeHeader(unittest.TestCase):
    ROOT = Path(__file__).resolve().parents[1]

    def test_search_header_exists_with_core_ops(self):
        header = (self.ROOT / "native" / "include" /
                  "vtool_search.hpp").read_text(encoding="utf-8")
        for symbol in ("tokenize", "expand_query", "SearchIndex", "bm25f",
                       "hashing_embedding", "rrf_fuse", "mmr_rerank",
                       "cluster_documents", "ProviderWeighter",
                       "LinUCBBandit", "ndcg", "advanced_rank"):
            self.assertIn(symbol, header)

    def test_native_cli_exposes_search_ops(self):
        main = (self.ROOT / "native" / "src" /
                "main.cpp").read_text(encoding="utf-8")
        for op in ('"tokenize"', '"expand"', '"bm25"', '"rrf"',
                   '"levenshtein"', '"canonical_url"', '"ndcg"'):
            self.assertIn(op, main)

    @unittest.skipUnless(os.environ.get("VTOOL_NATIVE_TEST") == "1",
                         "compilazione C++ solo con VTOOL_NATIVE_TEST=1")
    def test_native_compile_and_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = os.path.join(tmp, "test_search")
            subprocess.run(
                ["g++", "-std=c++20", "-Wall", "-Wextra", "-O2",
                 "-I", str(self.ROOT / "native" / "include"),
                 str(self.ROOT / "native" / "tests" / "test_search.cpp"),
                 "-o", binary],
                check=True, timeout=300)
            out = subprocess.run([binary], check=True,
                                 capture_output=True, text=True, timeout=60)
            self.assertIn("all native search tests passed", out.stdout)


if __name__ == "__main__":
    unittest.main()
