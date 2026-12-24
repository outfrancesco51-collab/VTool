"""Wave-3: provider registry, MCP, chat router, catalogo, logo, composite."""
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class TestProviderRegistry(unittest.TestCase):
    def test_registry_honest(self):
        from vtool.provider_registry import registry
        reg = registry()
        self.assertGreaterEqual(len(reg["providers"]), 10)
        self.assertIn("Nessuna garanzia", reg["honest_note"])
        self.assertIn("ytsearch", [e["prefix"]
                                   for e in reg["search_engines_ytdlp"]])

    def test_match_explain_percent(self):
        from vtool.provider_registry import match_explain
        m = match_explain("gattini divertenti",
                          {"title": "Gattini divertenti compilation",
                           "channel": "Cats", "score": 0.52})
        self.assertGreaterEqual(m["percent"], 60)
        self.assertTrue(m["reasons"])
        weak = match_explain("gattini", {"title": "Motori diesel",
                                         "score": 0.0})
        self.assertLess(weak["percent"], 20)

    def test_search_expanded_parallel_pagination_dedup(self):
        from vtool.provider_registry import search_expanded

        def fake(query, limit, sites):
            return ([{"id": f"{i}", "title": f"gattini video {i}",
                      "url": f"https://x.test/v/{i}", "platform": "fake",
                      "channel": f"canale {i % 7}", "score": 0.9 - i / 100}
                     for i in range(limit)], {})

        out = search_expanded("gattini", pages=3, per_page=10,
                              search_fn=fake)
        self.assertGreater(out["meta"]["fetched"], 50)
        self.assertGreater(out["meta"]["duplicates_removed"], 0)
        self.assertTrue(out["results"])
        self.assertIn("percent", out["results"][0]["match"])
        self.assertIn("preview", out["results"][0])


class TestMcpServer(unittest.TestCase):
    def test_initialize_list_call(self):
        from vtool.mcp_server import handle
        init = handle({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        self.assertEqual(init["result"]["serverInfo"]["name"], "vtool-mcp")
        tools = handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        names = [t["name"] for t in tools["result"]["tools"]]
        self.assertIn("vtool_search_expanded", names)
        self.assertIn("vtool_composite_info", names)
        call = handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                       "params": {"name": "vtool_chat_intent",
                                  "arguments": {"text": "crea un party"}}})
        payload = json.loads(call["result"]["content"][0]["text"])
        self.assertEqual(payload["intent"], "party")
        self.assertIsNone(handle({"method": "notifications/initialized"}))

    def test_mcp_configs_valid_json(self):
        for name in ("claude-desktop.json", "claude-code.mcp.json",
                     "gemini-settings.json"):
            data = json.loads((ROOT / "docs" / "mcp" / name)
                              .read_text(encoding="utf-8"))
            self.assertIn("vtool", data["mcpServers"])
        self.assertIn("mcp_servers.vtool",
                      (ROOT / "docs" / "mcp" / "codex-config.toml")
                      .read_text(encoding="utf-8"))


class TestChatRouter(unittest.TestCase):
    def test_intents_rules(self):
        from vtool.chat_torch import predict_intent
        self.assertEqual(predict_intent("che brano è dalla foto")["intent"],
                         "music_identify")
        self.assertEqual(predict_intent("bloom e keyframe sul layer")
                         ["intent"], "composite")
        self.assertEqual(predict_intent("ottimizza qwen su 6gb vram")
                         ["intent"], "hardware")

    def test_train_router_fallback_or_torch(self):
        from vtool.chat_torch import train_router
        with tempfile.TemporaryDirectory() as tmp:
            out = train_router(tmp, epochs=5)
            self.assertIn(out["backend"], ("pytorch", "numpy-fallback"))
            self.assertTrue(Path(out["path"]).exists())
            self.assertIn("non un LLM", out["note"])


class TestCatalogLogoComposite(unittest.TestCase):
    def test_feature_catalog_counts_and_honesty(self):
        from vtool.feature_catalog import catalog
        data = catalog()
        self.assertEqual(data["setting_count"], 406)
        self.assertGreaterEqual(data["total"], 400)
        self.assertGreater(data["by_status"]["planned"], 0)
        planned = [f["name"] for f in data["features"]
                   if f["status"] == "planned"]
        self.assertTrue(any("Migliaia" in n for n in planned))
        self.assertTrue(any("PSP" in n for n in planned))

    def test_logo_svg_and_generator(self):
        svg = (ROOT / "assets" / "icon.svg").read_text(encoding="utf-8")
        self.assertIn("logo ufficiale", svg)
        self.assertIn("#8b5cff", svg)
        self.assertTrue((ROOT / "scripts" / "make_logo.py").exists())
        self.assertTrue((ROOT / "frontend" / "public" / "icon.svg").exists())

    def test_composite_crate_and_ui(self):
        lib = (ROOT / "rust" / "vtool-composite" / "src" / "lib.rs") \
            .read_text(encoding="utf-8")
        for token in ("NodeGraph", "Bloom", "Chromatic", "Transform3D",
                      "PlatformProfile", "PspLite", "flood_fill",
                      "brush_stamp", "to_png", "to_ppm"):
            self.assertIn(token, lib)
        self.assertIn("GPL", lib)  # nota licenza Venturi, niente copia
        ui = (ROOT / "frontend" / "src-vue" / "components"
              / "CompositeView.vue").read_text(encoding="utf-8")
        self.assertIn("Node graph", ui)
        self.assertIn("timeline", ui.lower())
        cli = (ROOT / "rust" / "vtool-cli" / "src" / "main.rs") \
            .read_text(encoding="utf-8")
        for token in ("SearchExpanded", "PartyCreate", "Composite",
                      "rights_confirmed", "McpInfo"):
            self.assertIn(token, cli)

    def test_web_endpoints_registered(self):
        web = (ROOT / "vtool" / "web.py").read_text(encoding="utf-8")
        for route in ("/api/search/expanded", "/api/providers/registry",
                      "/api/features/catalog", "/api/composite/info",
                      "/api/chatbot/intent"):
            self.assertIn(route, web)


if __name__ == "__main__":
    unittest.main()
