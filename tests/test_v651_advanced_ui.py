"""6.5.1.0 wave 2: extended search, RL ensemble, Vue/Vite UI wiring."""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class TestExtendedSearch(unittest.TestCase):
    def test_plan_variants_and_fanout_budget(self):
        from vtool.advanced_search import extended_search_plan
        plan = extended_search_plan("gattini divertenti gameplay",
                                    budget=96)
        self.assertEqual(plan["intent"], "game")
        kinds = {v["kind"] for v in plan["variants_weighted"]}
        self.assertTrue({"exact", "phrase", "intitle"} <= kinds)
        weights = [v["weight"] for v in plan["variants_weighted"]]
        self.assertEqual(weights, sorted(weights, reverse=True))
        total = sum(f["limit"] for f in plan["fanout"])
        self.assertGreaterEqual(total, 90)
        self.assertLessEqual(total, 110)
        self.assertEqual(plan["fanout"][0]["name"], "youtube")

    def test_rerank_dedup_mmr_explain(self):
        from vtool.advanced_search import rerank_results
        items = [
            {"title": "Gattini divertenti compilation",
             "url": "https://youtube.com/watch?v=1&utm_source=x",
             "channel": "A", "platform": "youtube", "score": 0.9},
            {"title": "Gattini divertenti compilation",
             "url": "https://www.youtube.com/watch?v=1",
             "channel": "A", "platform": "youtube", "score": 0.88},
            {"title": "Gattini divertenti compilation HD",
             "url": "https://youtube.com/watch?v=2",
             "channel": "A", "platform": "youtube", "score": 0.87},
            {"title": "Cani che giocano al parco",
             "url": "https://dailymotion.com/video/9",
             "channel": "B", "platform": "dailymotion", "score": 0.82},
        ]
        out, meta = rerank_results(items, "gattini divertenti")
        self.assertEqual(meta["duplicates_dropped"], 1)
        self.assertEqual(out[0]["url"].split("?")[0],
                         "https://youtube.com/watch")
        # MMR diversity: the different-provider item beats the
        # near-duplicate same-channel one despite lower raw score gap.
        titles = [o["title"] for o in out]
        self.assertLess(titles.index("Cani che giocano al parco"),
                        titles.index("Gattini divertenti compilation HD"))
        for item in out:
            self.assertIn("mmr_value", item["rerank"])
            self.assertNotIn("_relevance", item)


class _MockMember:
    def __init__(self, value):
        self.value = value
        self.updates = 0

    def predict_features(self, features):
        return self.value

    def update_features(self, features, event=None):
        self.updates += 1
        self.value += 0.01

    def stats(self):
        return {"engine": "mock", "updates": self.updates}


class TestAdvancedEnsemble(unittest.TestCase):
    def test_hedge_weights_move_toward_better_member(self):
        from vtool.rl_orchestrator import AdvancedRLEnsemble
        ens = AdvancedRLEnsemble({"good": _MockMember(0.4),
                                  "bad": _MockMember(-0.4)})
        before = ens.weights()
        out = ens.feedback([0.9, 0.5, 0.5, 0.5, 0.5, 0.5], "download")
        self.assertTrue(out["ok"])
        self.assertGreater(out["weights"]["good"], before["good"])
        self.assertEqual(set(out["propagated_to"]), {"good", "bad"})
        pred = ens.predict([0.9, 0.5, 0.5, 0.5, 0.5, 0.5])
        self.assertIn("disagreement", pred)
        self.assertGreater(pred["ucb"], 0)
        stats = ens.stats()
        self.assertEqual(stats["feedback_total"], 1)
        self.assertEqual(stats["replay"]["size"], 1)
        sample = ens.replay.sample(1)
        self.assertEqual(sample[0]["is_weight"], 1.0)

    def test_meta_state_roundtrip(self):
        from vtool.rl_orchestrator import AdvancedRLEnsemble
        ens = AdvancedRLEnsemble({"a": _MockMember(0.1)})
        ens.feedback([0.5] * 6, "like")
        clone = AdvancedRLEnsemble({"a": _MockMember(0.1)})
        clone.from_dict(ens.to_dict())
        self.assertEqual(clone.feedback_total, 1)
        self.assertEqual(clone.events, {"like": 1})


class TestVueUiWiring(unittest.TestCase):
    def test_frontend_package_and_sources(self):
        pkg = json.loads((ROOT / "frontend/package.json").read_text())
        self.assertEqual(pkg["version"], "6.5.1.0")
        self.assertIn("vue", pkg["dependencies"])
        self.assertIn("vite", pkg["devDependencies"])
        self.assertEqual(pkg["scripts"]["build:vue"], "vite build")
        app = (ROOT / "frontend/src-vue/App.vue").read_text()
        for endpoint in ("/api/search", "/api/rl/advanced",
                         "/api/rl/feedback"):
            self.assertIn(endpoint,
                          (ROOT / "frontend/src-vue/api.ts").read_text())
        self.assertIn("Piano di ricerca", app)
        self.assertIn("Ensemble RL", app)

    def test_built_ui_committed_and_served_route(self):
        index = ROOT / "frontend/dist-app/index.html"
        self.assertTrue(index.exists(),
                        "run npm --prefix frontend run build:vue")
        self.assertIn("/app/assets/", index.read_text())
        web = (ROOT / "vtool/web.py").read_text()
        for route in ('"/app"', '"/api/rl/advanced"',
                      '"/api/rl/feedback"', '"/api/search/plan"',
                      "rerank_results", "extended_search_plan"):
            self.assertIn(route, web)

    def test_readme_badges_and_limits(self):
        readme = (ROOT / "README.md").read_text()
        self.assertIn("img.shields.io", readme)
        self.assertIn("simpleicons", readme)
        self.assertIn("no facial recognition", readme.lower())
        self.assertIn("Vue", readme)


if __name__ == "__main__":
    unittest.main()
