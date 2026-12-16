"""Hardware planner: squeeze SSD/CPU/GPU/RAM for local models (v6.5).

Arithmetic estimates only (``is_measurement=False``): choose quantisation,
GPU layer offload, KV-cache size and context so a configurable local model
runs on small GPUs (6-8 GB VRAM) with system RAM/SSD as overflow tiers.
No model is ever downloaded automatically.
"""
from __future__ import annotations

import math
import os
import shutil
from dataclasses import asdict, dataclass

QUANT_BITS = {"Q2_K": 2.6, "IQ3_M": 3.4, "Q3_K_M": 3.9, "IQ4_XS": 4.3,
              "Q4_K_M": 4.8, "Q5_K_M": 5.7, "Q6_K": 6.6, "Q8_0": 8.5,
              "FP16": 16.0}


@dataclass
class HardwareProfile:
    vram_gb: float = 6.0
    ram_gb: float = 16.0
    cpu_threads: int = 0
    ssd_free_gb: float = 0.0

    def __post_init__(self):
        if self.cpu_threads <= 0:
            self.cpu_threads = os.cpu_count() or 4
        if self.ssd_free_gb <= 0:
            try:
                self.ssd_free_gb = shutil.disk_usage(".").free / 1e9
            except OSError:
                self.ssd_free_gb = 0.0


def weights_gb(params_b: float, quant: str) -> float:
    return params_b * QUANT_BITS[quant] / 8.0


def kv_cache_gb(context: int, layers: int = 36, kv_heads: int = 8,
                head_dim: int = 128, kv_bits: int = 8) -> float:
    # K and V tensors, grouped-query attention approximation.
    return 2 * layers * kv_heads * head_dim * context * kv_bits / 8 / 1e9


def plan_model(params_b: float, hw: HardwareProfile | None = None,
               context: int = 8192, quant: str | None = None,
               layers: int = 36) -> dict:
    """Pick the best quant/offload split for this machine."""
    hw = hw or HardwareProfile()
    usable_vram = max(1.0, hw.vram_gb - 0.7)  # display + runtime reserve
    kv = kv_cache_gb(context, layers=layers)
    candidates = []
    for q in QUANT_BITS:
        w = weights_gb(params_b, q)
        gpu_weights = min(w, max(0.0, usable_vram - kv))
        offload_frac = gpu_weights / w if w else 1.0
        ram_needed = (w - gpu_weights) + 2.0
        fits = ram_needed <= hw.ram_gb and w <= max(hw.ssd_free_gb, w)
        # Rough bandwidth model: GPU ~300 GB/s, RAM ~25 GB/s, active
        # params approximated as params for dense, 10% for MoE handled by
        # caller via params_b being *active* billions when known.
        tps = 1.0 / max(1e-9, (gpu_weights / 300.0 +
                                (w - gpu_weights) / 25.0)) if w else 0.0
        quality = QUANT_BITS[q]
        score = (min(quality, 6.0) * 2 + 3 * math.log1p(tps)
                 - max(0.0, w - gpu_weights)) if fits else -1
        candidates.append({
            "quant": q, "weights_gb": round(w, 2),
            "gpu_weights_gb": round(gpu_weights, 2),
            "gpu_layers_fraction": round(offload_frac, 3),
            "kv_cache_gb": round(kv, 2), "context": context,
            "ram_needed_gb": round(ram_needed, 2), "fits": fits,
            "est_tokens_per_sec": round(min(tps, 200.0), 1),
            "score": round(score, 3)})
    chosen = None
    if quant:
        chosen = next((c for c in candidates if c["quant"] == quant), None)
    if chosen is None:
        fitting = [c for c in candidates if c["fits"]]
        chosen = max(fitting or candidates, key=lambda c: c["score"])
    tips = []
    if chosen["gpu_layers_fraction"] < 1.0:
        tips.append("MoE/partial offload: keep attention+shared experts on "
                    "GPU, stream routed experts from RAM (llama.cpp "
                    "-cmoe / --n-cpu-moe), mmap weights from SSD.")
    if context > 8192 and hw.vram_gb <= 8:
        tips.append("Long context on small VRAM: use q8_0 KV cache and "
                    "sliding-window/RoPE scaling instead of full KV.")
    tips.append("Enable prompt-cache reuse + ngram speculative decoding "
                "in llama.cpp for faster repeated agent-loop turns.")
    return {"hardware": asdict(hw), "params_b": params_b,
            "chosen": chosen, "candidates": candidates, "tips": tips,
            "is_measurement": False,
            "note": "Estimates, not measurements. No auto-download."}


# Verified-on-web configurable catalog (Dec 2026). Custom ids always allowed
# via VTOOL_MODEL / settings; unverified future names are never hardcoded
# as if they existed.
MODEL_CATALOG = [
    {"id": "Qwen/Qwen3-8B", "kind": "chat", "params_b": 8.0,
     "note": "Dense chat; Q4_K_M fits 6 GB VRAM at 8K context."},
    {"id": "Qwen/Qwen3-4B", "kind": "chat", "params_b": 4.0,
     "note": "Fast dense chat/code assist on 6 GB VRAM, higher quant."},
    {"id": "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF", "kind": "code",
     "params_b": 30.5, "active_b": 3.3,
     "note": "MoE coder: ~16.4 GB IQ4_XS; on 6 GB VRAM use CPU-MoE "
             "offload + RAM/SSD mmap (reported usable, slower)."},
    {"id": "mradermacher/Qwen3-VL-8B-Instruct-abliterated-v2-GGUF",
     "kind": "vision", "params_b": 8.0,
     "note": "Vision reverse search; Q4_K_M ~5 GB + mmproj."},
    {"id": "custom", "kind": "any", "params_b": 0,
     "note": "Set VTOOL_MODEL to any local/Unsloth/GGUF model id, "
             "including newer Qwen releases when you have them."},
]


def catalog_for(hw: HardwareProfile | None = None) -> list[dict]:
    hw = hw or HardwareProfile()
    out = []
    for m in MODEL_CATALOG:
        entry = dict(m)
        if m["params_b"]:
            entry["plan"] = plan_model(m["params_b"], hw)["chosen"]
        out.append(entry)
    return out
