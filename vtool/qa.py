"""Quality assurance avanzato di VTool (offline, deterministico).

Controlli: compilazione sorgenti, import di ogni modulo, CLI --help di
ogni sottocomando, smoke CLI offline, handler web in-process
(GET /, /api/health, /icon.svg, POST /api/tts/plan, /api/chat),
roundtrip settings, TTS plan, tool extra. Report JSON onesto:
ogni check ha nome/esito/dettaglio; nessun check viene dichiarato
verde senza essere stato eseguito.
"""
from __future__ import annotations

import compileall
import importlib
import io
import json
import pkgutil
import subprocess
import sys
import tempfile
import threading
import urllib.request
from contextlib import redirect_stderr, redirect_stdout
from http.server import ThreadingHTTPServer
from pathlib import Path


def _check(results, name, fn):
    try:
        detail = fn()
        results.append({"name": name, "ok": True,
                        "detail": str(detail or "ok")[:300]})
    except Exception as exc:  # QA deve riportare, non crashare
        results.append({"name": name, "ok": False,
                        "detail": f"{type(exc).__name__}: {exc}"[:300]})


def _cli(argv):
    from .cli import main
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        try:
            code = main(argv)
        except SystemExit as exc:  # --help/--version
            code = exc.code or 0
    return code, out.getvalue() + err.getvalue()


def run_qa(quick: bool = False, root: str | Path | None = None) -> dict:
    root = Path(root or Path(__file__).resolve().parent.parent)
    results: list[dict] = []

    def compile_sources():
        ok = compileall.compile_dir(str(root / "vtool"), quiet=2,
                                    maxlevels=2)
        ok = compileall.compile_file(str(root / "vtool_launcher.py"),
                                     quiet=2) and ok
        assert ok, "compileall fallito"
        return "vtool/ + launcher compilano"
    _check(results, "compile", compile_sources)

    def imports():
        import vtool
        names = [m.name for m in pkgutil.iter_modules(vtool.__path__)]
        for n in sorted(names):
            importlib.import_module(f"vtool.{n}")
        return f"{len(names)} moduli importati: {', '.join(sorted(names))}"
    _check(results, "imports", imports)

    def cli_help():
        code, out = _cli(["--help"])
        assert code == 0 and "search" in out
        subs = ["search", "keywords", "channel", "download", "web",
                "doctor", "stats", "profiles", "train", "scene",
                "preview", "images", "settings", "llm", "qwen", "lens",
                "frame", "vision-model", "ml", "allinone", "codegen",
                "agent-loop", "hardware", "search-plan", "anim",
                "tts", "tools", "qa", "ai", "computer", "vision-pro",
                "imagegen", "stream", "search-ai", "music"]
        for s in subs:
            code, _ = _cli([s, "--help"])
            assert code == 0, f"{s} --help exit {code}"
        return f"--help ok per {len(subs)} sottocomandi"
    _check(results, "cli-help", cli_help)

    smoke = [["--version"], ["doctor"], ["vision-model", "--vram", "8"],
             ["profiles", "list"], ["stats"], ["anim", "apps"],
             ["anim", "color", "blu", "desaturato"], ["allinone", "tools"],
             ["tts", "status"], ["tts", "plan", "Prova voce navigatore"],
             ["tools", "dedupe", "https://x.it/a?utm_source=z",
              "https://x.it/a"], ["hardware", "--vram", "6"],
             ["search-plan", "conan", "ep", "3"],
             ["keywords", "Lyon", "among", "us"],
             ["settings", "show"], ["ai", "detect"], ["ai", "opencode-config"],
             ["computer", "system"], ["computer", "games"],
             ["vision-pro", "catalog"], ["vision-pro", "track-demo"],
             ["imagegen", "catalog"], ["imagegen", "finetune-plan"],
             ["stream", "info"], ["search-ai", "status"], ["music", "state"]]
    def cli_smoke():
        for argv in smoke:
            code, out = _cli(argv)
            assert code == 0, f"{argv} exit {code}: {out[-200:]}"
        return f"{len(smoke)} smoke CLI offline ok"
    _check(results, "cli-smoke", cli_smoke)

    def settings_roundtrip():
        from .settings import load_settings, update_settings
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "settings.json"
            s = update_settings({"tts_rate": 9, "tts_backend": "piper",
                                 "scoring_engine": "beta"}, p)
            assert s.tts_rate == 2.0 and s.tts_backend == "piper"
            assert load_settings(p).scoring_engine == "beta"
        return "settings validate/clamp/roundtrip"
    _check(results, "settings", settings_roundtrip)

    def tts_plan():
        from .tts import backend_status, speech_plan
        plan = speech_plan("Sig. Rossi, tra 2,5 km svolta a destra. "
                           "Vedi https://example.com")
        assert plan["ok"] and plan["lang"] == "it-IT"
        assert "example.com" not in plan["utterances"][0]["text"]
        return f"utterance={len(plan['utterances'])} {backend_status()}"
    _check(results, "tts", tts_plan)

    def web_handler():
        from .rl import ContextualBandit
        from .web import PAGE, make_handler
        assert "speechSynthesis" in PAGE and "Google italiano" in PAGE
        with tempfile.TemporaryDirectory() as td:
            srv = ThreadingHTTPServer(
                ("127.0.0.1", 0),
                make_handler(ContextualBandit(profile="qa"), td, False))
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                base = f"http://127.0.0.1:{srv.server_address[1]}"
                def get(path):
                    with urllib.request.urlopen(base + path,
                                                timeout=10) as r:
                        return r.status, r.read()
                def post(path, payload):
                    req = urllib.request.Request(
                        base + path, method="POST",
                        data=json.dumps(payload).encode(),
                        headers={"Content-Type": "application/json"})
                    with urllib.request.urlopen(req, timeout=10) as r:
                        return r.status, json.loads(r.read())
                code, body = get("/")
                assert code == 200 and b"VTool" in body
                code, body = get("/api/health")
                health = json.loads(body)
                assert code == 200 and health["ok"] and health["tts"]
                code, body = get("/icon.svg")
                assert code == 200 and b"<svg" in body
                code, plan = post("/api/tts/plan",
                                  {"text": "Ciao Francy, ricerca pronta."})
                assert code == 200 and plan["ok"]
                code, chat = post("/api/chat",
                                  {"question": "cosa hai trovato?"})
                assert code == 200 and "answer" in chat
                code, models = get("/v1/models")
                assert code == 200 and json.loads(models)["data"]
                code, comp = post("/v1/chat/completions",
                                  {"messages": [{"role": "user",
                                                 "content": "ciao"}]})
                assert code == 200 and comp["choices"]
                code, subs = post("/api/tools/subtitles",
                                  {"text": "1\n00:00:01,000 --> "
                                           "00:00:02,000\nCiao\n",
                                   "format": "vtt"})
                assert code == 200 and subs["cues"] == 1
            finally:
                srv.shutdown(); srv.server_close()
        return "GET /, health, icon, POST tts/chat/subtitles"
    _check(results, "web", web_handler)

    if not quick:
        def unit_tests():
            proc = subprocess.run(
                [sys.executable, "-m", "unittest", "discover", "-s",
                 str(root / "tests")],
                capture_output=True, text=True, timeout=600,
                cwd=str(root))
            tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
            assert proc.returncode == 0, " | ".join(tail)
            return " | ".join(tail)
        _check(results, "unit-tests", unit_tests)

    passed = sum(1 for r in results if r["ok"])
    return {"ok": passed == len(results), "passed": passed,
            "total": len(results), "checks": results,
            "note": "QA offline: rete/provider live, GPU, PyInstaller e "
                    "voci del browser non sono verificati qui"}


__all__ = ["run_qa"]
