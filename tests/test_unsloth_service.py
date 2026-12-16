"""Test offline del servizio Qwen/Unsloth: mock/fake, nessuna rete,
nessun download, nessun import reale di unsloth/torch."""
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vtool.unsloth_module_service import (
    DEFAULT_MODEL, CompressedSSDCache, QwenServiceConfig, UnslothQwenService,
    extractive_answer, kv_cache_bytes, plan_inference, resolve_model,
    weights_gb,
)

CONTEXT = ("Il gatto dorme sul divano tutto il pomeriggio. "
           "La batteria della moto va ricaricata ogni mese in inverno. "
           "Il treno per Napoli parte alle otto dal binario tre.")


def make_service(tmp, loader=None, **settings):
    settings.setdefault("cache_dir", str(Path(tmp) / "cache"))
    cfg = QwenServiceConfig.from_settings(settings, env={})
    return UnslothQwenService(config=cfg, loader=loader)


class TestConfig(unittest.TestCase):
    def test_defaults(self):
        cfg = QwenServiceConfig.from_settings(None, env={})
        self.assertEqual(cfg.model, DEFAULT_MODEL)
        self.assertEqual(cfg.model, "Qwen/Qwen3-8B")
        self.assertEqual(cfg.vram_gb, 8.0)
        self.assertFalse(cfg.allow_download)   # nessun download automatico
        self.assertFalse(cfg.auto_load)

    def test_settings_dict_and_nested_section(self):
        cfg = QwenServiceConfig.from_settings(
            {"unsloth": {"qwen_model": "Qwen/Qwen3-4B",
                         "quantization": "8", "max_seq_len": 8192},
             "vram_gb": 12}, env={})
        self.assertEqual(cfg.spec().model_id, "Qwen/Qwen3-4B")
        self.assertEqual(cfg.quantization, "8bit")
        self.assertEqual(cfg.max_seq_len, 8192)
        self.assertEqual(cfg.vram_gb, 12.0)

    def test_env_wins_over_settings(self):
        cfg = QwenServiceConfig.from_settings(
            {"qwen_model": "Qwen/Qwen3-4B", "quantization": "8bit"},
            env={"VTOOL_QWEN_MODEL": "Qwen/Qwen3-1.7B",
                 "VTOOL_QWEN_QUANTIZATION": "4bit",
                 "VTOOL_ALLOW_MODEL_DOWNLOAD": "1"})
        self.assertEqual(cfg.model, "Qwen/Qwen3-1.7B")
        self.assertEqual(cfg.quantization, "4bit")
        self.assertTrue(cfg.allow_download)

    def test_invalid_values_ignored_and_clamped(self):
        cfg = QwenServiceConfig.from_settings(
            {"quantization": "3bit", "cache_compression": "zip",
             "max_seq_len": 10**9, "cpu_cores": 0}, env={})
        self.assertEqual(cfg.quantization, "auto")
        self.assertEqual(cfg.cache_compression, "zlib")
        self.assertLessEqual(cfg.max_seq_len, 262144)
        self.assertGreaterEqual(cfg.cpu_cores, 1)

    def test_user_variants_dict_and_env_json(self):
        cfg = QwenServiceConfig.from_settings(
            {"qwen_model": "mio-qwen",
             "qwen_variants": {"mio-qwen": {
                 "id": "utente/Qwen3-custom", "params_b": 6.5,
                 "layers": 30, "hidden_size": 3072}}}, env={})
        spec = cfg.spec()
        self.assertEqual((spec.model_id, spec.params_b, spec.layers),
                         ("utente/Qwen3-custom", 6.5, 30))
        self.assertFalse(spec.estimated)
        env_cfg = QwenServiceConfig.from_settings(None, env={
            "VTOOL_QWEN_MODEL": "piccolo",
            "VTOOL_QWEN_VARIANTS": json.dumps(
                {"piccolo": "Qwen/Qwen3-0.6B"})})
        self.assertEqual(env_cfg.spec().params_b, 0.6)
        bad = QwenServiceConfig.from_settings(
            None, env={"VTOOL_QWEN_VARIANTS": "{non-json"})
        self.assertEqual(bad.variants, {})  # JSON invalido ignorato

    def test_unknown_model_estimated_from_name(self):
        spec = resolve_model("qualcuno/Qwen3-20B-merged")
        self.assertEqual(spec.params_b, 20.0)
        self.assertTrue(spec.estimated)
        self.assertFalse(resolve_model("Qwen3-4B").estimated)


class TestCache(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.now = [1_000_000.0]
        self.cache = CompressedSSDCache(
            Path(self.tmp.name) / "c", max_bytes=4096, ttl_s=100,
            compression="zlib", clock=lambda: self.now[0])

    def tearDown(self):
        self.tmp.cleanup()

    def test_roundtrip_and_compression(self):
        payload = ("video gattini " * 200).encode()
        self.assertTrue(self.cache.put("k", payload))
        self.assertEqual(self.cache.get("k"), payload)
        self.assertLess(self.cache.stats()["bytes"], len(payload) // 4)
        self.assertEqual(self.cache.stats()["hits"], 1)
        self.assertIsNone(self.cache.get("assente"))

    def test_lzma_and_json(self):
        cache = CompressedSSDCache(Path(self.tmp.name) / "lz",
                                   compression="lzma",
                                   clock=lambda: self.now[0])
        self.assertTrue(cache.put_json("j", {"testo": "ciao", "n": 3}))
        self.assertEqual(cache.get_json("j"), {"testo": "ciao", "n": 3})

    def test_ttl_expiry(self):
        self.cache.put("k", b"dati")
        self.now[0] += 101
        self.assertIsNone(self.cache.get("k"))
        self.assertEqual(self.cache.stats()["expired"], 1)
        self.assertEqual(self.cache.stats()["entries"], 0)

    def test_lru_eviction_keeps_recently_read(self):
        # Ogni voce ~1.1 KB compressa (dati poco comprimibili via hash).
        import hashlib
        blob = lambda seed: b"".join(
            hashlib.sha256(f"{seed}-{i}".encode()).digest()
            for i in range(32))
        for name in ("a", "b", "c"):
            self.cache.put(name, blob(name))
            self.now[0] += 1
        self.assertIsNotNone(self.cache.get("a"))  # a diventa recente
        self.now[0] += 1
        self.cache.put("d", blob("d"))             # forza eviction
        self.assertIsNone(self.cache.get("b"))     # b era il meno recente
        self.assertIsNotNone(self.cache.get("a"))
        self.assertGreaterEqual(self.cache.stats()["evictions"], 1)
        self.assertLessEqual(self.cache.stats()["bytes"], 4096)

    def test_checksum_corruption_is_miss_and_removed(self):
        self.cache.put("k", b"contenuto integro")
        (path,) = Path(self.tmp.name, "c").glob("*.cache")
        raw = bytearray(path.read_bytes())
        raw[-1] ^= 0xFF
        path.write_bytes(bytes(raw))
        self.assertIsNone(self.cache.get("k"))
        self.assertEqual(self.cache.stats()["corrupt"], 1)
        self.assertEqual(self.cache.stats()["entries"], 0)

    def test_oversize_rejected(self):
        import os
        self.assertFalse(self.cache.put("big", os.urandom(8192)))
        self.assertEqual(self.cache.stats()["entries"], 0)


class TestPlanner(unittest.TestCase):
    def cfg(self, **kw):
        return QwenServiceConfig.from_settings(kw, env={})

    def test_kv_cache_formula(self):
        spec = resolve_model("Qwen/Qwen3-8B")  # 36 layer, 8 teste, 128 dim
        expected = 2 * 36 * 8 * 128 * 2 * 4096
        self.assertEqual(kv_cache_bytes(spec, 4096), expected)
        self.assertEqual(kv_cache_bytes(spec, 4096, batch=4), expected * 4)
        self.assertEqual(kv_cache_bytes(spec, 4096, kv_bits=8), expected // 2)

    def test_8b_on_8gb_vram_chooses_4bit_and_fits(self):
        plan = plan_inference(self.cfg())  # default Qwen3-8B, 8 GB
        self.assertEqual(plan.quantization, "4bit")
        self.assertTrue(plan.fits_vram)
        self.assertEqual(plan.cpu_offload_gb, 0.0)
        self.assertAlmostEqual(plan.weights_gb, weights_gb(
            resolve_model(DEFAULT_MODEL), "4bit"), places=3)
        self.assertGreaterEqual(plan.recommended_batch, 1)
        self.assertFalse(plan.is_measurement)

    def test_small_model_prefers_higher_precision(self):
        plan = plan_inference(self.cfg(qwen_model="Qwen/Qwen3-1.7B"))
        self.assertEqual(plan.quantization, "16bit")
        plan4 = plan_inference(self.cfg(qwen_model="Qwen/Qwen3-4B"))
        self.assertEqual(plan4.quantization, "8bit")

    def test_forced_8bit_8b_offloads_to_ram(self):
        plan = plan_inference(self.cfg(quantization="8bit"))
        self.assertEqual(plan.quantization, "8bit")
        self.assertFalse(plan.fits_vram)
        self.assertGreater(plan.cpu_offload_gb, 0)
        self.assertGreater(plan.offload_layers, 0)
        self.assertGreater(plan.ram_needed_gb, plan.cpu_offload_gb)
        self.assertTrue(plan.fits_ram)
        self.assertTrue(any("offload" in w for w in plan.warnings))

    def test_batch_shrinks_with_longer_sequences(self):
        short = plan_inference(self.cfg(), seq_len=1024)
        long = plan_inference(self.cfg(), seq_len=32768)
        self.assertGreater(short.max_batch_by_memory,
                           long.max_batch_by_memory)
        capped = plan_inference(self.cfg(), seq_len=1024, batch=999)
        self.assertLess(capped.recommended_batch, 999)
        self.assertTrue(any("batch" in w for w in capped.warnings))

    def test_speculative_placeholder_never_active(self):
        plain = plan_inference(self.cfg()).speculative_decoding
        self.assertFalse(plain["active"])
        self.assertIn("nessun draft model", plain["reason"])
        with_draft = plan_inference(self.cfg(
            qwen_draft_model="Qwen/Qwen3-0.6B")).speculative_decoding
        self.assertEqual(with_draft["draft_model"], "Qwen/Qwen3-0.6B")
        self.assertFalse(with_draft["active"])   # placeholder dichiarato
        self.assertTrue(with_draft["placeholder"])

    def test_tokens_per_sec_is_model_not_measurement(self):
        est = plan_inference(self.cfg()).tokens_per_sec_estimate
        self.assertFalse(est["is_measurement"])
        self.assertIn("non e' un benchmark", est["method"])
        self.assertLess(est["decode_low"], est["decode_mid"])
        self.assertLess(est["decode_mid"], est["decode_high"])
        # Offload via PCIe: la stima deve calare, non salire.
        offloaded = plan_inference(
            self.cfg(quantization="8bit")).tokens_per_sec_estimate
        self.assertLess(offloaded["decode_mid"], est["decode_mid"])
        # Banda doppia dichiarata -> stima circa doppia (modello trasparente).
        fast = plan_inference(self.cfg(
            gpu_bandwidth_gb_s=600)).tokens_per_sec_estimate
        self.assertAlmostEqual(fast["decode_mid"], est["decode_mid"] * 2,
                               delta=1.0)


class FakeBackend:
    def __init__(self):
        self.calls = []

    def generate(self, prompt, max_new_tokens=256, temperature=0.7):
        self.calls.append((prompt, max_new_tokens, temperature))
        return "risposta del fake backend"


class TestService(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_generate_fallback_extractive_no_load_no_download(self):
        loader = mock.Mock(side_effect=AssertionError("non deve caricare"))
        svc = make_service(self.tmp.name, loader=loader)
        out = svc.generate("Quando va ricaricata la batteria della moto?",
                           context=CONTEXT)
        loader.assert_not_called()
        self.assertEqual(out["backend"], "extractive_fallback")
        self.assertIn("batteria della moto", out["text"])
        self.assertIn("nessun LLM attivo", out["text"])
        self.assertIn("estrattiva", out["warning"])
        self.assertFalse(out["cached"])

    def test_extractive_without_context_invents_nothing(self):
        text = extractive_answer("Qual e' la capitale della Francia?")
        self.assertIn("Contesto assente", text)
        self.assertNotIn("Parigi", text)

    def test_fake_backend_load_generate_and_cache(self):
        backend = FakeBackend()
        loader = mock.Mock(return_value=backend)
        svc = make_service(self.tmp.name, loader=loader)
        self.assertTrue(svc.load())
        loader.assert_called_once()
        first = svc.generate("ciao", context="contesto di prova")
        second = svc.generate("ciao", context="contesto di prova")
        self.assertEqual(first["backend"], "unsloth")
        self.assertEqual(first["text"], "risposta del fake backend")
        self.assertIn("contesto di prova", backend.calls[0][0])
        self.assertTrue(second["cached"])
        self.assertEqual(len(backend.calls), 1)  # seconda da cache SSD

    def test_load_failure_falls_back_honestly(self):
        loader = mock.Mock(side_effect=ImportError("unsloth assente"))
        svc = make_service(self.tmp.name, loader=loader, auto_load=True)
        out = svc.generate("batteria moto?", context=CONTEXT)
        self.assertEqual(out["backend"], "extractive_fallback")
        self.assertIn("caricamento fallito", out["warning"])
        self.assertIn("download automatico disabilitato", svc.load_error)
        self.assertFalse(svc.status()["backend_loaded"])

    def test_lazy_unsloth_import_passes_local_files_only(self):
        seen = {}

        class FakeFastLanguageModel:
            @staticmethod
            def from_pretrained(**kwargs):
                seen.update(kwargs)
                return mock.Mock(), mock.Mock()

            @staticmethod
            def for_inference(model):
                seen["for_inference"] = True

        fake_module = types.ModuleType("unsloth")
        fake_module.FastLanguageModel = FakeFastLanguageModel
        svc = make_service(self.tmp.name)  # nessun loader iniettato
        with mock.patch.dict(sys.modules, {"unsloth": fake_module}):
            self.assertTrue(svc.load())
        self.assertEqual(seen["model_name"], DEFAULT_MODEL)
        self.assertTrue(seen["local_files_only"])   # niente download
        self.assertTrue(seen["load_in_4bit"])       # piano 8B su 8 GB
        self.assertFalse(seen["load_in_8bit"])
        self.assertTrue(seen["for_inference"])

    def test_status_reports_plan_without_loading(self):
        loader = mock.Mock()
        svc = make_service(self.tmp.name, loader=loader)
        status = svc.status()
        loader.assert_not_called()
        self.assertEqual(status["model"], DEFAULT_MODEL)
        self.assertEqual(status["quantization_planned"], "4bit")
        self.assertEqual(status["fallback"], "extractive")
        self.assertFalse(status["speculative_decoding"]["active"])
        self.assertFalse(
            status["tokens_per_sec_estimate"]["is_measurement"])

    def test_empty_prompt_rejected(self):
        svc = make_service(self.tmp.name)
        with self.assertRaises(ValueError):
            svc.generate("   ")


if __name__ == "__main__":
    unittest.main()
