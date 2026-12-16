"""Test offline del servizio Qwen multimodale: mock/fake, nessuna rete,
nessun download, nessun import reale di diffusers/transformers/unsloth."""
import json
import math
import struct
import sys
import tempfile
import types
import unittest
import wave
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vtool.qwen_multimodal import (
    CATALOG, DEFAULT_IMAGE_MODEL, LoRAConfig, MultimodalConfig,
    QwenMultimodalService, build_prompt_pack, catalog, get_model,
    plan_multimodal, prepare_finetune, validate_dataset_jsonl,
    wav_metadata,
)


def make_wav(path, seconds=0.5, rate=16000, freq=440.0, amplitude=0.5):
    frames = int(seconds * rate)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(b"".join(
            struct.pack("<h", int(32767 * amplitude *
                                  math.sin(2 * math.pi * freq * i / rate)))
            for i in range(frames)))
    return path


def make_service(tmp=None, loader=None, **settings):
    cfg = MultimodalConfig.from_settings(settings, env={})
    return QwenMultimodalService(config=cfg, loader=loader)


class TestCatalog(unittest.TestCase):
    def test_image_models_license_and_turbo_steps(self):
        base = CATALOG["Qwen/Qwen-Image-2.1"]
        turbo = CATALOG["Qwen/Qwen-Image-2.1-Turbo"]
        self.assertEqual(base.params_b, 7.0)
        self.assertEqual(base.tasks, ("generate", "edit"))
        self.assertIn("non commerciale", base.license)
        self.assertIn("Qwen Research", turbo.license)
        self.assertEqual(turbo.default_steps, 8)
        self.assertEqual(turbo.default_guidance, 1.0)
        self.assertEqual(DEFAULT_IMAGE_MODEL, turbo.model_id)
        # Generatore 7B + text encoder ~8B: il totale conta in memoria.
        self.assertEqual(turbo.total_params_b, 15.0)

    def test_audio_tts_asr_catalog(self):
        ids = set(CATALOG)
        for expected in (
                "Qwen/Qwen2-Audio-7B-Instruct",
                "Qwen/Qwen3-Omni-30B-A3B-Instruct",
                "Qwen/Qwen3-Omni-30B-A3B-Thinking",
                "Qwen/Qwen3-Omni-30B-A3B-Captioner",
                "Qwen/Qwen2.5-Omni-3B", "Qwen/Qwen2.5-Omni-7B",
                "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
                "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
                "Qwen/Qwen3-ASR-0.6B", "Qwen/Qwen3-ASR-1.7B"):
            self.assertIn(expected, ids)
        omni = CATALOG["Qwen/Qwen3-Omni-30B-A3B-Instruct"]
        self.assertEqual((omni.params_b, omni.active_params_b), (30.0, 3.0))
        self.assertEqual(len(catalog("tts")), 2)
        self.assertEqual(len(catalog("asr")), 2)

    def test_unknown_model_estimated_from_name(self):
        spec = get_model("qualcuno/Qwen-Custom-13B", "audio")
        self.assertEqual(spec.params_b, 13.0)
        self.assertIn("stimati", spec.notes)
        self.assertEqual(get_model("Qwen3-ASR-0.6B").model_id,
                         "Qwen/Qwen3-ASR-0.6B")


class TestConfig(unittest.TestCase):
    def test_defaults_no_download_no_autoload_8gb(self):
        cfg = MultimodalConfig.from_settings(None, env={})
        self.assertEqual((cfg.vram_gb, cfg.ram_gb), (8.0, 16.0))
        self.assertFalse(cfg.allow_download)
        self.assertFalse(cfg.auto_load)
        self.assertFalse(cfg.trust_remote_code)

    def test_settings_nested_and_existing_vtool_keys(self):
        cfg = MultimodalConfig.from_settings(
            {"vram_gb": 8, "quantization": "none",
             "qwen_multimodal": {"image_model": "Qwen/Qwen-Image-2.1",
                                 "image_width": 1025}}, env={})
        self.assertEqual(cfg.image_model, "Qwen/Qwen-Image-2.1")
        self.assertEqual(cfg.quantization, "bf16")   # "none" -> bf16
        self.assertEqual(cfg.image_width, 1024)      # multiplo di 16

    def test_env_wins_and_shared_fallbacks(self):
        cfg = MultimodalConfig.from_settings(
            {"image_model": "Qwen/Qwen-Image-2.1", "vram_gb": 24},
            env={"VTOOL_MM_IMAGE_MODEL": "Qwen/Qwen-Image-2.1-Turbo",
                 "VTOOL_VRAM_GB": "8", "VTOOL_RAM_GB": "16",
                 "VTOOL_ALLOW_MODEL_DOWNLOAD": "1"})
        self.assertEqual(cfg.image_model, "Qwen/Qwen-Image-2.1-Turbo")
        self.assertEqual(cfg.vram_gb, 8.0)
        self.assertTrue(cfg.allow_download)
        specific = MultimodalConfig.from_settings(None, env={
            "VTOOL_VRAM_GB": "24", "VTOOL_MM_VRAM_GB": "8"})
        self.assertEqual(specific.vram_gb, 8.0)  # VTOOL_MM_* vince

    def test_invalid_values_ignored_and_clamped(self):
        cfg = MultimodalConfig.from_settings(
            {"quantization": "3bit", "offload": "tutto",
             "image_steps": 9999, "guidance_scale": -2}, env={})
        self.assertEqual(cfg.quantization, "auto")
        self.assertEqual(cfg.offload, "auto")
        self.assertLessEqual(cfg.image_steps, 200)
        self.assertGreaterEqual(cfg.guidance_scale, 0.0)


class TestPlanner(unittest.TestCase):
    def cfg(self, **kw):
        return MultimodalConfig.from_settings(kw, env={})

    def test_turbo_on_8gb_4bit_sequential_offload_8_steps(self):
        plan = plan_multimodal(self.cfg(), "image")
        self.assertEqual(plan.steps, 8)
        self.assertEqual(plan.guidance_scale, 1.0)
        self.assertEqual(plan.quantization, "4bit")
        self.assertFalse(plan.fits_vram)      # 15B totali, non solo 7B
        self.assertEqual(plan.offload, "sequential")
        self.assertGreater(plan.cpu_offload_gb, 0)
        self.assertTrue(plan.fits_ram)        # 16 GB RAM bastano
        self.assertEqual(plan.recommended_batch, 1)
        self.assertFalse(plan.is_measurement)
        self.assertTrue(any("non commerciale" in w for w in plan.warnings))

    def test_base_image_40_steps_and_turbo_override_warns(self):
        base = plan_multimodal(
            self.cfg(image_model="Qwen/Qwen-Image-2.1"), "image")
        self.assertEqual(base.steps, 40)
        override = plan_multimodal(self.cfg(), "image", steps=30)
        self.assertEqual(override.steps, 30)
        self.assertTrue(any("8 step" in w for w in override.warnings))

    def test_large_resolution_recommended_downscale_on_8gb(self):
        plan = plan_multimodal(self.cfg(), "image", width=2048, height=2048)
        self.assertLess(plan.recommended_width, 2048)
        self.assertEqual(plan.recommended_width % 16, 0)
        self.assertTrue(any("rischioso" in w for w in plan.warnings))

    def test_omni_30b_does_not_fit_16gb_ram_even_4bit(self):
        plan = plan_multimodal(
            self.cfg(audio_model="Qwen/Qwen3-Omni-30B-A3B-Instruct"),
            "audio")
        self.assertEqual(plan.quantization, "4bit")
        self.assertFalse(plan.fits_vram)
        self.assertFalse(plan.fits_ram)       # 30B x 0.55 = 16.5 GB pesi
        self.assertTrue(any("Qwen2.5-Omni-7B" in w for w in plan.warnings))
        self.assertTrue(any("MoE" in w for w in plan.warnings))

    def test_small_models_fit_without_quantization(self):
        tts = plan_multimodal(self.cfg(), "tts")
        self.assertEqual(tts.quantization, "bf16")
        self.assertTrue(tts.fits_vram)
        self.assertEqual(tts.offload, "none")
        omni3 = plan_multimodal(
            self.cfg(audio_model="Qwen/Qwen2.5-Omni-3B"), "audio")
        self.assertTrue(omni3.fits_vram)
        audio7 = plan_multimodal(self.cfg(), "audio")  # Qwen2.5-Omni-7B
        self.assertEqual(audio7.quantization, "4bit")
        self.assertTrue(audio7.fits_vram)

    def test_forced_bf16_image_warns_and_offloads(self):
        plan = plan_multimodal(self.cfg(quantization="bf16"), "image")
        self.assertEqual(plan.quantization, "bf16")
        self.assertFalse(plan.fits_vram)
        self.assertTrue(any("forzata" in w for w in plan.warnings))

    def test_unknown_kind_rejected(self):
        with self.assertRaises(ValueError):
            plan_multimodal(self.cfg(), "video")


class TestWavMetadata(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_sine_wave_statistics(self):
        path = make_wav(self.dir / "tono.wav", seconds=0.5, amplitude=0.5)
        meta = wav_metadata(path)
        self.assertTrue(meta["supported"])
        self.assertEqual(meta["sample_rate_hz"], 16000)
        self.assertAlmostEqual(meta["duration_s"], 0.5, places=2)
        self.assertAlmostEqual(meta["peak"], 0.5, delta=0.02)
        self.assertAlmostEqual(meta["rms"], 0.5 / math.sqrt(2), delta=0.02)
        self.assertLess(meta["silence_ratio"], 0.05)

    def test_silence_and_non_wav_honest(self):
        silent = make_wav(self.dir / "silenzio.wav", amplitude=0.0)
        self.assertEqual(wav_metadata(silent)["silence_ratio"], 1.0)
        fake = self.dir / "audio.mp3"
        fake.write_bytes(b"ID3 non e' un wav")
        meta = wav_metadata(fake)
        self.assertFalse(meta["supported"])
        self.assertIn("error", meta)
        self.assertNotIn("rms", meta)          # nessun numero inventato
        missing = wav_metadata(self.dir / "assente.wav")
        self.assertFalse(missing["supported"])


class FakeImage:
    def __init__(self):
        self.saved = None

    def save(self, path):
        self.saved = path
        Path(path).write_bytes(b"\x89PNG fake")


class FakeImageBackend:
    def __init__(self):
        self.calls = []

    def generate_image(self, prompt, num_inference_steps=None, seed=None,
                       **kw):
        self.calls.append((prompt, num_inference_steps, seed, kw))
        return types.SimpleNamespace(images=[FakeImage()])


class FakeAudioBackend:
    def analyze_audio(self, audio_path, prompt="", task="describe"):
        return f"[{task}] risposta fake su {Path(audio_path).name}: {prompt}"


class FakeTTSBackend:
    def synthesize_speech(self, text, output_path=None, **kw):
        return b"RIFFfake-wav"


class TestFallbacks(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_image_fallback_prompt_pack_no_fake_image(self):
        loader = mock.Mock(side_effect=AssertionError("non deve caricare"))
        svc = make_service(loader=loader)
        out = svc.generate_image("un faro a Napoli al tramonto", seed=7,
                                 output_path=self.dir / "faro.png")
        loader.assert_not_called()
        self.assertFalse(out["ok"])
        self.assertEqual(out["backend"], "prompt_pack_fallback")
        self.assertIsNone(out["image_path"])
        self.assertFalse((self.dir / "faro.png").exists())
        pack_path = Path(out["prompt_pack_path"])
        self.assertTrue(pack_path.name.endswith(".prompt.json"))
        pack = json.loads(pack_path.read_text())
        self.assertEqual(pack["steps"], 8)     # Turbo
        self.assertEqual(pack["seed"], 7)
        self.assertIn("pack_sha256", pack)
        self.assertIn("nessuna immagine generata", pack["note"])

    def test_edit_fallback_references_input_and_validates(self):
        source = self.dir / "input.png"
        source.write_bytes(b"\x89PNG")
        svc = make_service()
        out = svc.edit_image("aggiungi un cielo stellato", source)
        pack = out["prompt_pack"]
        self.assertEqual(out["task"], "edit")
        self.assertEqual(len(pack["input_images"]), 1)
        self.assertIn("sha256", pack["input_images"][0])
        with self.assertRaises(FileNotFoundError):
            svc.edit_image("x", self.dir / "assente.png")
        with self.assertRaises(ValueError):
            svc.generate_image("   ")

    def test_audio_fallback_metadata_only_no_invented_transcript(self):
        path = make_wav(self.dir / "voce.wav")
        svc = make_service()
        out = svc.transcribe(path)
        self.assertFalse(out["ok"])
        self.assertEqual(out["backend"], "wav_metadata_fallback")
        self.assertIsNone(out["transcript"])
        self.assertIsNone(out["text"])
        self.assertTrue(out["metadata"]["supported"])
        self.assertIn("nessuna trascrizione", out["warning"])
        caption = svc.caption_audio(path)
        self.assertIsNone(caption["caption"])
        self.assertEqual(caption["model"],
                         "Qwen/Qwen3-Omni-30B-A3B-Captioner")
        with self.assertRaises(FileNotFoundError):
            svc.analyze_audio(self.dir / "assente.wav")

    def test_tts_fallback_speech_pack_no_fake_wav(self):
        svc = make_service()
        out = svc.synthesize_speech("Ciao Francy, benvenuto.",
                                    output_path=self.dir / "voce.wav",
                                    language="it")
        self.assertFalse(out["ok"])
        self.assertIsNone(out["audio_path"])
        self.assertFalse((self.dir / "voce.wav").exists())
        self.assertIn("audio finto", out["warning"])
        pack_out = svc.synthesize_speech(
            "Ciao.", output_path=self.dir / "pack.json")
        self.assertTrue(Path(pack_out["speech_pack_path"]).is_file())
        self.assertEqual(pack_out["speech_pack"]["model"],
                         "Qwen/Qwen3-TTS-12Hz-0.6B-Base")


class TestBackends(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_fake_image_backend_via_injected_loader(self):
        backend = FakeImageBackend()
        seen = {}

        def loader(kind, spec, cfg, plan):
            seen.update(kind=kind, model=spec.model_id, steps=plan.steps)
            return backend

        svc = make_service(loader=loader)
        self.assertTrue(svc.load("image"))
        out = svc.generate_image("un tram a Milano", seed=3,
                                 output_path=self.dir / "tram.png")
        self.assertTrue(out["ok"])
        self.assertEqual(seen, {"kind": "image",
                                "model": DEFAULT_IMAGE_MODEL, "steps": 8})
        self.assertEqual(backend.calls[0][1], 8)   # step Turbo passati
        self.assertTrue(Path(out["image_path"]).is_file())

    def test_fake_audio_and_tts_backends(self):
        svc = make_service(loader={"audio": FakeAudioBackend(),
                                   "tts": FakeTTSBackend()})
        self.assertTrue(svc.load("audio"))
        self.assertTrue(svc.load("tts"))
        path = make_wav(self.dir / "a.wav")
        out = svc.analyze_audio(path, prompt="Che suono e'?")
        self.assertTrue(out["ok"])
        self.assertIn("risposta fake", out["text"])
        speech = svc.synthesize_speech("Prova voce.",
                                       output_path=self.dir / "out.wav")
        self.assertTrue(speech["ok"])
        self.assertEqual(Path(speech["audio_path"]).read_bytes(),
                         b"RIFFfake-wav")

    def test_load_failure_falls_back_honestly(self):
        loader = mock.Mock(side_effect=ImportError("diffusers assente"))
        svc = make_service(loader=loader, auto_load=True)
        out = svc.generate_image("un gatto")
        self.assertEqual(out["backend"], "prompt_pack_fallback")
        self.assertIn("caricamento fallito", out["warning"])
        self.assertIn("download automatico disabilitato",
                      svc.load_errors["image"])

    def test_lazy_diffusers_import_local_files_only_and_offload(self):
        seen = {}

        class FakePipe:
            @classmethod
            def from_pretrained(cls, model_id, **kwargs):
                seen.update(model_id=model_id, **kwargs)
                return cls()

            def enable_sequential_cpu_offload(self):
                seen["sequential_offload"] = True

            def enable_vae_slicing(self):
                seen["vae_slicing"] = True

        fake = types.ModuleType("diffusers")
        fake.QwenImage21Pipeline = FakePipe
        svc = make_service(cache_dir=str(self.dir / "cache"))
        with mock.patch.dict(sys.modules, {"diffusers": fake}):
            self.assertTrue(svc.load("image"))
        self.assertEqual(seen["model_id"], DEFAULT_IMAGE_MODEL)
        self.assertTrue(seen["local_files_only"])   # niente download
        self.assertTrue(seen["sequential_offload"])  # piano 8 GB VRAM
        self.assertTrue(seen["vae_slicing"])

    def test_lazy_transformers_import_quantization_and_local_only(self):
        seen = {}

        class FakeModel:
            @classmethod
            def from_pretrained(cls, model_id, **kwargs):
                seen.update(model_id=model_id, **kwargs)
                return cls()

        class FakeProcessor:
            @classmethod
            def from_pretrained(cls, model_id, **kwargs):
                seen["processor_local_only"] = kwargs.get("local_files_only")
                return cls()

        fake = types.ModuleType("transformers")
        fake.Qwen2_5OmniForConditionalGeneration = FakeModel
        fake.AutoProcessor = FakeProcessor
        fake.BitsAndBytesConfig = lambda **kw: ("bnb", kw)
        svc = make_service()
        with mock.patch.dict(sys.modules, {"transformers": fake}):
            self.assertTrue(svc.load("audio"))
        self.assertEqual(seen["model_id"], "Qwen/Qwen2.5-Omni-7B")
        self.assertTrue(seen["local_files_only"])
        self.assertFalse(seen["trust_remote_code"])
        self.assertEqual(seen["quantization_config"],
                         ("bnb", {"load_in_4bit": True,
                                  "load_in_8bit": False}))
        self.assertTrue(seen["processor_local_only"])

    def test_lazy_unsloth_import_when_preferred(self):
        seen = {}

        class FakeFastVisionModel:
            @staticmethod
            def from_pretrained(model_id, **kwargs):
                seen.update(model_id=model_id, **kwargs)
                return mock.Mock(), mock.Mock()

            @staticmethod
            def for_inference(model):
                seen["for_inference"] = True

        fake = types.ModuleType("unsloth")
        fake.FastVisionModel = FakeFastVisionModel
        svc = make_service(prefer_unsloth=True)
        with mock.patch.dict(sys.modules, {"unsloth": fake}):
            self.assertTrue(svc.load("audio"))
        self.assertTrue(seen["local_files_only"])
        self.assertTrue(seen["load_in_4bit"])
        self.assertTrue(seen["for_inference"])

    def test_status_without_loading_anything(self):
        loader = mock.Mock(side_effect=AssertionError("non deve caricare"))
        svc = make_service(loader=loader)
        status = svc.status()
        loader.assert_not_called()
        self.assertEqual(status["backends_loaded"], [])
        self.assertEqual(status["fallback"]["image"], "prompt_pack")
        self.assertEqual(status["fallback"]["tts"], "speech_pack")
        self.assertEqual(status["plans"]["image"]["steps"], 8)
        self.assertFalse(status["allow_download"])


class TestDatasetValidator(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        make_wav(self.dir / "a.wav")
        (self.dir / "img.png").write_bytes(b"\x89PNG")

    def tearDown(self):
        self.tmp.cleanup()

    def test_valid_image_and_asr_datasets(self):
        image = validate_dataset_jsonl(
            [{"prompt": "un faro", "image": "img.png"},
             {"caption": "un tram"}], "image", check_files=False)
        self.assertTrue(image["ok"])
        self.assertEqual(image["valid"], 2)
        asr_path = self.dir / "asr.jsonl"
        asr_path.write_text(json.dumps(
            {"audio": "a.wav", "transcript": "ciao mondo"}) + "\n")
        asr = validate_dataset_jsonl(asr_path, "asr")  # path relativo ok
        self.assertTrue(asr["ok"])

    def test_errors_duplicates_and_bad_json_per_line(self):
        dataset = self.dir / "bad.jsonl"
        dataset.write_text("\n".join([
            json.dumps({"audio": "a.wav", "transcript": "ciao"}),
            json.dumps({"audio": "a.wav", "transcript": "ciao"}),  # dup
            json.dumps({"audio": "manca.wav", "transcript": "x"}),
            json.dumps({"audio": "a.wav"}),                        # no testo
            "{json rotto",
        ]) + "\n")
        report = validate_dataset_jsonl(dataset, "asr")
        self.assertFalse(report["ok"])
        self.assertEqual(report["total"], 5)
        self.assertEqual(report["duplicates"], 1)
        lines = {e["line"] for e in report["errors"]}
        self.assertEqual(lines, {3, 4, 5})
        self.assertTrue(any("JSON invalido" in err
                            for e in report["errors"] for err in e["errors"]))

    def test_messages_format_and_missing_dataset(self):
        report = validate_dataset_jsonl([{
            "messages": [
                {"role": "user", "content": [
                    {"type": "audio", "audio": "a.wav"},
                    {"type": "text", "text": "trascrivi"}]},
                {"role": "assistant", "content": "ciao mondo"}]}],
            "omni", check_files=False)
        self.assertTrue(report["ok"])
        missing = validate_dataset_jsonl(self.dir / "assente.jsonl", "tts")
        self.assertFalse(missing["ok"])
        self.assertIn("non trovato", missing["errors"][0]["errors"][0])


class TestFinetunePrepare(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        (self.dir / "img.png").write_bytes(b"\x89PNG")
        self.dataset = self.dir / "train.jsonl"
        self.dataset.write_text(json.dumps(
            {"prompt": "un faro", "image": "img.png"}) + "\n")

    def tearDown(self):
        self.tmp.cleanup()

    def test_lora_config_validation(self):
        lora = LoRAConfig(r=9999, dropout=5, learning_rate=1.0,
                          target_modules=["q_proj", ""])
        self.assertLessEqual(lora.r, 256)
        self.assertLessEqual(lora.dropout, 0.9)
        self.assertLessEqual(lora.learning_rate, 1e-2)
        self.assertEqual(lora.target_modules, ("q_proj",))
        with self.assertRaises(ValueError):
            LoRAConfig(task="video")

    def test_prepare_command_not_executed(self):
        cfg = MultimodalConfig.from_settings(None, env={})
        with mock.patch("subprocess.run") as run, \
                mock.patch("subprocess.Popen") as popen:
            result = prepare_finetune(cfg, LoRAConfig(
                task="image", dataset_path=str(self.dataset),
                output_dir=str(self.dir / "lora")))
        run.assert_not_called()
        popen.assert_not_called()
        self.assertTrue(result["prepared"])
        self.assertFalse(result["executed"])
        self.assertIn("NON eseguito", result["note"])
        self.assertTrue(result["dataset"]["ok"])
        self.assertEqual(result["command"][1], "train_qwen_lora.py")
        self.assertIn("--lora-r", result["command"])
        self.assertEqual(result["env"]["HF_HUB_OFFLINE"], "1")
        self.assertIn("FastVisionModel", result["script"])
        self.assertIn("TODO utente", result["script"])
        # Licenza non commerciale della base immagine segnalata.
        self.assertTrue(any("non commerciale" in w
                            for w in result["warnings"]))
        memory = result["memory"]
        self.assertFalse(memory["is_measurement"])
        self.assertGreater(memory["trainable_params_estimate"], 0)

    def test_prepare_invalid_dataset_and_service_wrapper(self):
        svc = make_service()
        result = svc.prepare_finetune(
            {"task": "asr", "base_model": "Qwen/Qwen3-ASR-0.6B",
             "dataset_path": str(self.dir / "assente.jsonl")})
        self.assertFalse(result["executed"])
        self.assertFalse(result["dataset"]["ok"])
        self.assertTrue(any("dataset non valido" in w
                            for w in result["warnings"]))


if __name__ == "__main__":
    unittest.main()
