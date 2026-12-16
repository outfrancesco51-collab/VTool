"""All-in-one toolkit (v6.5): game tools + local code generation.

VTool grows from video finder into a hub: the same local model service
(Unsloth/Qwen, configurable) powers code generation, while deterministic
offline game utilities (asset manifest, palette, save backup plan, FPS /
frame-time math, mod scan) need no model at all. Nothing executes
generated code automatically; codegen returns text + a review checklist.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path

TOOL_REGISTRY = {
    "video_search": "Multi-site video/image search with RL ranking",
    "frame_reverse": "Find a video/source from a frame or MP4",
    "lens": "Image analysis: objects, scene, colors, text",
    "rag_chat": "Chat over search results with citations",
    "codegen": "Generate code with a local Unsloth/Qwen model",
    "game_assets": "Asset manifest + duplicate detection for game folders",
    "game_palette": "Extract a color palette from an image (bytes)",
    "game_perf": "FPS / frame-time / resolution scaling math",
    "save_backup": "Plan (never silently run) a save-game backup",
    "mod_scan": "Scan a mod folder: files, sizes, suspicious scripts",
    "animation": "OpenToonz/CSP/Procreate/Photoshop palettes, frame "
                 "palette, RL colour finder, xsheet/timing, bundles",
}


def list_tools() -> dict:
    return {"tools": TOOL_REGISTRY, "count": len(TOOL_REGISTRY)}


# -- game tools ---------------------------------------------------------

def asset_manifest(root: str, max_files: int = 5000) -> dict:
    base = Path(root)
    if not base.is_dir():
        return {"ok": False, "error": f"not a directory: {root}"}
    files, by_hash, total = [], {}, 0
    for path in sorted(base.rglob("*")):
        if not path.is_file() or len(files) >= max_files:
            continue
        data_hash = hashlib.sha256()
        try:
            with path.open("rb") as fh:
                for chunk in iter(lambda: fh.read(65536), b""):
                    data_hash.update(chunk)
            size = path.stat().st_size
        except OSError:
            continue
        digest = data_hash.hexdigest()
        rel = str(path.relative_to(base))
        files.append({"path": rel, "size": size, "sha256": digest[:16]})
        by_hash.setdefault(digest, []).append(rel)
        total += size
    dupes = [v for v in by_hash.values() if len(v) > 1]
    return {"ok": True, "root": str(base), "files": len(files),
            "total_bytes": total, "duplicates": dupes,
            "manifest": files[:200]}


def palette_from_rgb(pixels: list[tuple[int, int, int]],
                     colors: int = 6) -> list[dict]:
    """Median-cut-ish palette from raw RGB tuples (offline, testable)."""
    if not pixels:
        return []
    buckets: dict[tuple[int, int, int], int] = {}
    for r, g, b in pixels:
        key = (r // 32 * 32, g // 32 * 32, b // 32 * 32)
        buckets[key] = buckets.get(key, 0) + 1
    ranked = sorted(buckets.items(), key=lambda kv: -kv[1])[:colors]
    total = len(pixels)
    return [{"hex": "#%02x%02x%02x" % k, "share": round(v / total, 3)}
            for k, v in ranked]


def perf_math(fps: float, width: int = 1920, height: int = 1080,
              scale: float = 1.0) -> dict:
    if fps <= 0:
        return {"ok": False, "error": "fps must be > 0"}
    pixels = width * height * scale * scale
    return {"ok": True, "fps": fps, "frame_ms": round(1000 / fps, 2),
            "megapixels": round(pixels / 1e6, 2),
            "mpix_per_sec": round(pixels * fps / 1e6, 1),
            "verdict": ("smooth" if fps >= 60 else
                        "playable" if fps >= 30 else "choppy")}


def save_backup_plan(root: str, dest: str) -> dict:
    base = Path(root)
    if not base.exists():
        return {"ok": False, "error": f"not found: {root}"}
    count = sum(1 for p in base.rglob("*") if p.is_file()) \
        if base.is_dir() else 1
    return {"ok": True, "source": str(base), "dest": dest,
            "files": count, "executed": False,
            "note": "Plan only. Run your backup tool/copy manually; "
                    "VTool never deletes or overwrites saves."}


_SUSPICIOUS = re.compile(r"\b(os\.system|subprocess|eval\(|exec\(|"
                         r"Invoke-Expression|rm\s+-rf|del\s+/s)\b")


def mod_scan(root: str, max_files: int = 2000) -> dict:
    base = Path(root)
    if not base.is_dir():
        return {"ok": False, "error": f"not a directory: {root}"}
    exts: dict[str, int] = {}
    flags, total = [], 0
    for path in sorted(base.rglob("*")):
        if not path.is_file() or total >= max_files:
            continue
        total += 1
        exts[path.suffix.lower()] = exts.get(path.suffix.lower(), 0) + 1
        if path.suffix.lower() in (".py", ".lua", ".js", ".ps1", ".bat",
                                   ".sh") and path.stat().st_size < 200_000:
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if _SUSPICIOUS.search(text):
                flags.append(str(path.relative_to(base)))
    return {"ok": True, "files": total, "extensions": exts,
            "review_scripts": flags,
            "note": "Heuristic review list, not a malware verdict."}


# -- code generation ----------------------------------------------------

def codegen_prompt(task: str, language: str = "python",
                   context: str = "") -> dict:
    system = (f"You are a senior {language} engineer. Write clean, "
              "tested, commented code. No placeholders. Explain briefly, "
              "then give one complete code block.")
    user = task.strip()
    if context.strip():
        user += f"\n\nContext:\n{context.strip()[:6000]}"
    return {"system": system, "user": user, "language": language}


def codegen(task: str, language: str = "python", context: str = "",
            service=None) -> dict:
    """Generate code via the local Unsloth/Qwen service if loaded.

    Without a loaded model this returns the exact prompt + setup plan
    instead of pretending to generate (honest fallback).
    """
    prompt = codegen_prompt(task, language, context)
    if service is None:
        try:
            from .unsloth_module_service import UnslothQwenService
            service = UnslothQwenService()
        except Exception:
            service = None
    generated, backend = None, "prompt-only"
    if service is not None:
        try:
            result = service.generate(
                prompt["user"], system=prompt["system"])
            text = result.get("text") if isinstance(result, dict) \
                else str(result)
            if text and "fallback" not in str(
                    result.get("backend", "")).lower():
                generated, backend = text, str(result.get("backend",
                                                          "local-model"))
        except Exception as exc:  # never crash the hub on model errors
            backend = f"prompt-only ({type(exc).__name__})"
    return {"task": task, "language": language, "prompt": prompt,
            "generated": generated, "backend": backend,
            "review_checklist": [
                "Read the code before running it",
                "Run its tests / a syntax check",
                "Check licenses of any copied snippets"],
            "executed": False}
