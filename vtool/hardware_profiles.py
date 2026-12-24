"""Hardware profiles + auto-tune for local LLMs (6.5.1.0).

Presets for the machines Francy actually targets — 8 GB RAM / 6 GB VRAM,
12 GB VRAM, 16 GB RAM — plus live detection (CPU cores, RAM, free SSD).
``auto_tune`` turns (model size, profile, context, format) into concrete
runtime flags for Ollama, llama.cpp/Unsloth GGUF and vLLM AWQ: quantisation,
GPU layers, all-but-one CPU threads, batch/ubatch, KV-cache quantisation,
mmap from NVMe, prompt cache. Estimates, never measurements; nothing is
downloaded automatically — the user picks the model (including Qwen
abliterated/uncensored builds they already have).
"""
from __future__ import annotations

import os
import shutil

from .hardware import HardwareProfile, plan_model, weights_gb, QUANT_BITS

__all__ = ["PRESETS", "detect_machine", "auto_tune", "profiles_payload"]

PRESETS: dict[str, dict] = {
    "8gb-ram-6gb-vram": {
        "label": "8 GB RAM · 6 GB VRAM (laptop gaming)",
        "ram_gb": 8.0, "vram_gb": 6.0,
        "advice": "Modelli 4-8B Q4_K_M quasi tutti in GPU; contesto 8K, "
                  "KV q8_0, batch piccolo, niente mlock (RAM scarsa)."},
    "12gb-vram": {
        "label": "12 GB VRAM · 16 GB RAM (desktop)",
        "ram_gb": 16.0, "vram_gb": 12.0,
        "advice": "8B Q6/Q8 o 14B Q4 in GPU; contesto 16-32K con KV q8_0; "
                  "vision 8B + mmproj comodi."},
    "16gb-ram": {
        "label": "16 GB RAM · 8 GB VRAM",
        "ram_gb": 16.0, "vram_gb": 8.0,
        "advice": "8B Q5/Q6 in GPU, MoE 30B-A3B con esperti su RAM/SSD "
                  "mmap; contesto 16K."},
    "cpu-only": {
        "label": "Solo CPU · 16 GB RAM",
        "ram_gb": 16.0, "vram_gb": 0.0,
        "advice": "4B Q4_K_M, tutti i core meno uno, mmap da NVMe, "
                  "contesto 4-8K; lento ma usabile per chat/RAG."},
    "workstation": {
        "label": "Workstation · 32 GB RAM · 24 GB VRAM",
        "ram_gb": 32.0, "vram_gb": 24.0,
        "advice": "14-32B Q5/Q6 o AWQ in GPU, contesto 32K+, batch grande."},
}

# AWQ/GPTQ are ~4-bit weight-only; map onto the GGUF bit table for sizing.
_FORMAT_QUANTS = {
    "gguf": list(QUANT_BITS),
    "awq": ["AWQ-4bit"], "gptq": ["GPTQ-4bit"], "bnb-4bit": ["NF4-4bit"],
}
_FORMAT_BITS = {"AWQ-4bit": 4.25, "GPTQ-4bit": 4.25, "NF4-4bit": 4.5}


def detect_machine() -> dict:
    ram_gb = 0.0
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    ram_gb = int(line.split()[1]) / 1e6
                    break
    except OSError:
        pass
    if not ram_gb:
        try:
            ram_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf(
                "SC_PHYS_PAGES") / 1e9
        except (ValueError, OSError, AttributeError):
            ram_gb = 0.0
    try:
        ssd_free = shutil.disk_usage(".").free / 1e9
    except OSError:
        ssd_free = 0.0
    cores = os.cpu_count() or 4
    return {"cpu_cores": cores, "threads_recommended": max(1, cores - 1),
            "ram_gb": round(ram_gb, 1), "ssd_free_gb": round(ssd_free, 1),
            "note": "VRAM non rilevabile in modo portabile: scegli il "
                    "profilo o imposta vram_gb nelle impostazioni."}


def _profile(name: str | None, ram_gb=None, vram_gb=None) -> tuple[str, HardwareProfile]:
    machine = detect_machine()
    preset = PRESETS.get(name or "")
    ram = float(ram_gb or (preset or {}).get("ram_gb")
                or machine["ram_gb"] or 16.0)
    vram = float(vram_gb if vram_gb is not None
                 else (preset or {}).get("vram_gb", 6.0))
    return (name if preset else "custom"), HardwareProfile(
        vram_gb=vram, ram_gb=ram, cpu_threads=machine["cpu_cores"],
        ssd_free_gb=machine["ssd_free_gb"])


def auto_tune(params_b: float = 8.0, profile: str | None = "12gb-vram",
              context: int = 8192, fmt: str = "gguf",
              ram_gb=None, vram_gb=None, vision: bool = False) -> dict:
    """Concrete runtime config for one model on one machine profile."""
    fmt = (fmt or "gguf").lower()
    name, hw = _profile(profile, ram_gb, vram_gb)
    machine = detect_machine()
    threads = machine["threads_recommended"]
    context = max(1024, min(int(context), 131072))
    if hw.vram_gb <= 6 and context > 16384:
        context = 16384  # KV would eat the whole card
    if fmt in ("awq", "gptq", "bnb-4bit"):
        quant = _FORMAT_QUANTS[fmt][0]
        w_gb = params_b * _FORMAT_BITS[quant] / 8.0
        plan = {"quant": quant, "weights_gb": round(w_gb, 2),
                "gpu_layers_fraction": 1.0 if w_gb + 1.2 <= hw.vram_gb
                else round(max(0.0, (hw.vram_gb - 1.2)) / w_gb, 3)
                if w_gb else 1.0,
                "fits": w_gb + 1.2 <= hw.vram_gb or hw.vram_gb == 0,
                "context": context}
    else:
        plan = plan_model(params_b, hw, context=context)["chosen"]
        quant = plan["quant"]
    gpu_frac = plan.get("gpu_layers_fraction", 1.0)
    # 36-layer class models; scale layers by fraction (llama.cpp -ngl).
    gpu_layers = 999 if gpu_frac >= 0.99 else max(0, round(36 * gpu_frac))
    batch = 512 if hw.vram_gb >= 12 else 256 if hw.vram_gb >= 6 else 128
    mmproj_gb = 0.9 if vision else 0.0
    return {
        "profile": name, "label": PRESETS.get(name, {}).get("label", "Custom"),
        "hardware": {"ram_gb": hw.ram_gb, "vram_gb": hw.vram_gb,
                     "cpu_cores": machine["cpu_cores"],
                     "ssd_free_gb": machine["ssd_free_gb"]},
        "model": {"params_b": params_b, "format": fmt, "quant": quant,
                  "weights_gb": plan.get("weights_gb"),
                  "mmproj_gb": mmproj_gb, "context": context,
                  "fits": bool(plan.get("fits", True))},
        "runtime": {
            "gpu_layers": gpu_layers, "threads": threads,
            "threads_batch": threads, "batch": batch, "ubatch": batch // 2,
            "kv_cache_quant": "q8_0" if hw.vram_gb <= 12 else "f16",
            "mmap": True, "mlock": hw.ram_gb >= 16 and gpu_frac < 1.0,
            "flash_attention": hw.vram_gb > 0,
            "prompt_cache": True, "ssd_cache": "mmap weights from NVMe; "
            "keep model dir on the fastest SSD, avoid swap thrash",
        },
        "ollama_options": {"num_ctx": context, "num_gpu": gpu_layers,
                           "num_thread": threads, "num_batch": batch,
                           "use_mmap": True},
        "llama_cpp_flags": (
            f"-ngl {gpu_layers} -t {threads} -tb {threads} -c {context} "
            f"-b {batch} -ub {batch // 2} --cache-type-k q8_0 "
            f"--cache-type-v q8_0 --flash-attn on --mmap "
            f"--prompt-cache ~/.vtool/prompt.cache"),
        "vllm_flags": (f"--quantization {fmt} --max-model-len {context} "
                       f"--gpu-memory-utilization 0.92 "
                       f"--enable-prefix-caching") if fmt != "gguf" else None,
        "advice": PRESETS.get(name, {}).get("advice", ""),
        "is_measurement": False,
        "note": "Stime di pianificazione, non misure. Nessun download "
                "automatico: modello scelto dall'utente (anche Qwen "
                "abliterated/uncensored già presenti in locale).",
    }


def profiles_payload(params_b: float = 8.0, context: int = 8192,
                     fmt: str = "gguf") -> dict:
    return {"machine": detect_machine(),
            "presets": {name: {**preset,
                               "tune": auto_tune(params_b, name, context, fmt)}
                        for name, preset in PRESETS.items()}}
