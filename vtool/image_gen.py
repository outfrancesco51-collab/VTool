"""Generatore immagini integrato configurabile locale + fine-tuning.

Modello di riferimento: Qwen/Qwen-Image-2.1 e Turbo (catalogo in
qwen_multimodal), backend diffusers opzionale. Altri modelli avanzati
configurabili via env/CLI (FLUX, SDXL, Qwen-Image) sempre locali:
nessun download automatico, generazione solo se diffusers+torch e i
pesi sono gia' presenti o l'utente abilita esplicitamente il download
con VTOOL_IMAGE_ALLOW_DOWNLOAD=1.

Fine-tuning: generazione di config LoRA/DreamBooth (dataset, rank,
lr, step, VRAM plan) e comando di training pronto da lanciare con
diffusers/Unsloth; VTool non avvia training pesanti in automatico.
"""
from __future__ import annotations

import json
import os
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path

IMAGE_CATALOG = {
    "Qwen/Qwen-Image-2.1": {
        "params_b": 7.0, "total_b": 15.0, "steps": 40, "guidance": 4.0,
        "edit": True, "license_note": "controlla licenza modello",
        "vram_4bit_gb": 10, "vram_bf16_gb": 30,
        "note": "generazione+editing, testo nelle immagini forte"},
    "Qwen/Qwen-Image-2.1-Turbo": {
        "params_b": 7.0, "total_b": 15.0, "steps": 8, "guidance": 1.0,
        "edit": True, "license_note": "controlla licenza modello",
        "vram_4bit_gb": 10, "vram_bf16_gb": 30,
        "note": "8 step, veloce su 8-12GB con offload/quantizzazione"},
    "black-forest-labs/FLUX.1-schnell": {
        "params_b": 12.0, "total_b": 12.0, "steps": 4, "guidance": 0.0,
        "edit": False, "license_note": "Apache-2.0 (schnell)",
        "vram_4bit_gb": 9, "vram_bf16_gb": 24, "note": "4 step, veloce"},
    "black-forest-labs/FLUX.1-dev": {
        "params_b": 12.0, "total_b": 12.0, "steps": 28, "guidance": 3.5,
        "edit": False, "license_note": "licenza non commerciale",
        "vram_4bit_gb": 10, "vram_bf16_gb": 24, "note": "qualita alta"},
    "stabilityai/stable-diffusion-xl-base-1.0": {
        "params_b": 3.5, "total_b": 3.5, "steps": 30, "guidance": 7.0,
        "edit": False, "license_note": "OpenRAIL",
        "vram_4bit_gb": 6, "vram_bf16_gb": 10,
        "note": "leggero, ecosistema LoRA enorme"},
}
DEFAULT_MODEL = "Qwen/Qwen-Image-2.1-Turbo"


@dataclass
class ImageGenConfig:
    model: str = field(default_factory=lambda: os.environ.get(
        "VTOOL_IMAGE_MODEL", DEFAULT_MODEL))
    width: int = 1024
    height: int = 1024
    steps: int = 0                # 0 = default catalogo
    guidance: float = -1.0        # -1 = default catalogo
    seed: int = -1
    vram_gb: float = field(default_factory=lambda: float(
        os.environ.get("VTOOL_VRAM_GB", "8")))
    quantization: str = "4bit"    # 4bit | 8bit | bf16
    cpu_offload: bool = True
    allow_download: bool = field(default_factory=lambda:
                                 os.environ.get(
                                     "VTOOL_IMAGE_ALLOW_DOWNLOAD") == "1")
    output_dir: str = field(default_factory=lambda: os.environ.get(
        "VTOOL_IMAGE_OUT", "downloads/images-gen"))

    def resolved(self) -> dict:
        spec = IMAGE_CATALOG.get(self.model, {})
        steps = self.steps or spec.get("steps", 30)
        guidance = self.guidance if self.guidance >= 0 \
            else spec.get("guidance", 4.0)
        need = spec.get("vram_4bit_gb" if self.quantization == "4bit"
                        else "vram_bf16_gb", 12)
        fits = self.vram_gb >= need or self.cpu_offload
        return {"model": self.model, "spec": spec, "steps": steps,
                "guidance": guidance, "width": self.width,
                "height": self.height, "seed": self.seed,
                "vram_gb": self.vram_gb, "vram_needed_est": need,
                "quantization": self.quantization,
                "cpu_offload": self.cpu_offload, "fits_est": fits,
                "allow_download": self.allow_download,
                "note": "stime VRAM indicative; offload CPU/SSD aiuta "
                        "su 6-8GB ma rallenta"}


def image_gen_status(cfg: ImageGenConfig | None = None) -> dict:
    cfg = cfg or ImageGenConfig()
    status = {"diffusers": False, "torch": False, "cuda": False}
    try:
        import diffusers  # noqa: F401
        status["diffusers"] = True
    except Exception:
        pass
    try:
        import torch
        status["torch"] = True
        status["cuda"] = bool(torch.cuda.is_available())
    except Exception:
        pass
    status["plan"] = cfg.resolved()
    status["ready"] = status["diffusers"] and status["torch"]
    status["hint"] = None if status["ready"] else \
        "pip install diffusers torch (opzionale, pesante); pesi locali " \
        "o VTOOL_IMAGE_ALLOW_DOWNLOAD=1"
    return status


def generate_image(prompt: str, cfg: ImageGenConfig | None = None,
                   negative: str = "", init_image: str = "") -> dict:
    """Genera (o edita) un'immagine in locale via diffusers."""
    cfg = cfg or ImageGenConfig()
    if not str(prompt).strip():
        return {"ok": False, "error": "prompt vuoto"}
    status = image_gen_status(cfg)
    if not status["ready"]:
        return {"ok": False, "error": "diffusers/torch assenti",
                "status": status}
    plan = cfg.resolved()
    try:
        import torch
        from diffusers import AutoPipelineForText2Image
        dtype = torch.bfloat16
        kwargs = {"torch_dtype": dtype}
        if not cfg.allow_download:
            kwargs["local_files_only"] = True
        pipe = AutoPipelineForText2Image.from_pretrained(cfg.model,
                                                         **kwargs)
        if cfg.cpu_offload:
            pipe.enable_model_cpu_offload()
        elif status["cuda"]:
            pipe = pipe.to("cuda")
        gen = None
        if cfg.seed >= 0:
            gen = torch.Generator("cpu").manual_seed(cfg.seed)
        result = pipe(prompt, negative_prompt=negative or None,
                      width=cfg.width, height=cfg.height,
                      num_inference_steps=plan["steps"],
                      guidance_scale=plan["guidance"], generator=gen)
        out_dir = Path(cfg.output_dir).expanduser()
        out_dir.mkdir(parents=True, exist_ok=True)
        import hashlib
        name = hashlib.sha256(
            f"{cfg.model}|{prompt}|{cfg.seed}".encode()).hexdigest()[:16]
        out = out_dir / f"vtool-{name}.png"
        result.images[0].save(out)
        return {"ok": True, "path": str(out), "plan": plan,
                "bytes": out.stat().st_size}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:400],
                "plan": plan}


# ------------------------------------------------------------- fine-tuning
@dataclass
class FinetuneConfig:
    base_model: str = DEFAULT_MODEL
    method: str = "lora"          # lora | dreambooth-lora | full
    dataset_dir: str = "dataset"
    output_dir: str = "finetune-out"
    rank: int = 16
    alpha: int = 32
    learning_rate: float = 1e-4
    epochs: int = 10
    batch_size: int = 1
    grad_accum: int = 4
    resolution: int = 1024
    vram_gb: float = 8.0
    trigger_word: str = "vtoolstyle"
    caption_ext: str = ".txt"

    def validate(self) -> "FinetuneConfig":
        if self.method not in ("lora", "dreambooth-lora", "full"):
            raise ValueError(f"method non valido: {self.method}")
        self.rank = max(2, min(256, int(self.rank)))
        self.epochs = max(1, min(200, int(self.epochs)))
        self.batch_size = max(1, min(16, int(self.batch_size)))
        return self

    def vram_estimate(self) -> dict:
        spec = IMAGE_CATALOG.get(self.base_model, {})
        base = spec.get("vram_4bit_gb", 10)
        extra = {"lora": 2, "dreambooth-lora": 3, "full": 18}[self.method]
        need = base + extra
        return {"vram_needed_est_gb": need, "vram_gb": self.vram_gb,
                "fits": self.vram_gb >= need,
                "advice": "LoRA 4bit + gradient checkpointing + offload "
                          "per 6-8GB; full fine-tune richiede GPU grande"}

    def to_dict(self) -> dict:
        d = asdict(self)
        d["vram"] = self.vram_estimate()
        return d


def scan_dataset(dataset_dir: str) -> dict:
    """Controlla dataset immagini+caption per fine-tuning."""
    base = Path(dataset_dir).expanduser()
    images = []
    if base.is_dir():
        for ext in ("*.png", "*.jpg", "*.jpeg", "*.webp"):
            images += list(base.rglob(ext))
    with_caption = [p for p in images
                    if p.with_suffix(".txt").exists()]
    return {"ok": base.is_dir(), "dir": str(base),
            "images": len(images), "with_caption": len(with_caption),
            "missing_caption": len(images) - len(with_caption),
            "ready": len(images) >= 5 and len(with_caption) == len(images),
            "note": "servono almeno ~5-20 immagini con caption .txt "
                    "omonime; trigger word nelle caption"}


def finetune_plan(cfg: FinetuneConfig | None = None) -> dict:
    """Config + comando training pronto (diffusers/Unsloth), non eseguito."""
    cfg = (cfg or FinetuneConfig()).validate()
    dataset = scan_dataset(cfg.dataset_dir)
    command = (
        "accelerate launch train_dreambooth_lora.py "
        f"--pretrained_model_name_or_path={cfg.base_model} "
        f"--instance_data_dir={cfg.dataset_dir} "
        f"--output_dir={cfg.output_dir} "
        f"--instance_prompt=\"{cfg.trigger_word}\" "
        f"--resolution={cfg.resolution} "
        f"--train_batch_size={cfg.batch_size} "
        f"--gradient_accumulation_steps={cfg.grad_accum} "
        f"--learning_rate={cfg.learning_rate} "
        f"--num_train_epochs={cfg.epochs} "
        f"--rank={cfg.rank} --gradient_checkpointing "
        "--mixed_precision=bf16")
    return {"ok": True, "config": cfg.to_dict(), "dataset": dataset,
            "command": command,
            "unsloth_note": "con Unsloth: carica base 4bit, LoRA "
                            f"r={cfg.rank}, stessa lr/epoch; esporta "
                            "adapter e caricalo in generate_image",
            "warning": "training NON avviato da VTool: revisione umana, "
                       "licenza modello/dataset e VRAM prima di lanciare"}


def write_finetune_config(path: str,
                          cfg: FinetuneConfig | None = None) -> dict:
    plan = finetune_plan(cfg)
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(plan, indent=2, ensure_ascii=False)
                      + "\n", encoding="utf-8")
    return {"ok": True, "path": str(target), "dataset": plan["dataset"]}


__all__ = ["IMAGE_CATALOG", "DEFAULT_MODEL", "ImageGenConfig",
           "image_gen_status", "generate_image", "FinetuneConfig",
           "scan_dataset", "finetune_plan", "write_finetune_config"]


# ------------------------------------------------------- prompt / batch / gallery
_STYLE_HINTS = {
    "photo": "photorealistic, natural light, 85mm lens, sharp detail",
    "anime": "anime key visual, clean lineart, cel shading",
    "manga": "black and white manga panel, screentones, ink lines",
    "cinematic": "cinematic frame, dramatic lighting, film grain",
    "product": "product photography, studio light, clean background",
}


def enhance_prompt(prompt: str, style: str = "",
                   quality: bool = True) -> dict:
    """Prompt engineering deterministico (niente LLM obbligatorio)."""
    base = " ".join(str(prompt).split())
    parts = [base]
    if style in _STYLE_HINTS:
        parts.append(_STYLE_HINTS[style])
    if quality:
        parts.append("high detail, coherent composition")
    negative = "blurry, deformed hands, extra fingers, watermark, text artifacts"
    return {"prompt": ", ".join(p for p in parts if p),
            "negative": negative, "style": style or None}


def batch_plan(prompts: list[str], cfg: ImageGenConfig | None = None,
               style: str = "") -> dict:
    """Piano batch: seed derivati, stima tempo relativa, file previsti."""
    cfg = cfg or ImageGenConfig()
    plan = cfg.resolved()
    items = []
    for i, prompt in enumerate(prompts):
        seed = cfg.seed + i if cfg.seed >= 0 else 1000 + i
        items.append({"index": i, "seed": seed,
                      **enhance_prompt(prompt, style)})
    # Stima onesta e relativa: step * megapixel, non secondi promessi.
    work = plan["steps"] * (cfg.width * cfg.height / 1e6) * len(items)
    return {"ok": bool(items), "model": cfg.model, "items": items,
            "relative_work_units": round(work, 1),
            "note": "unita relative step*MP; tempo reale dipende da GPU"}


def lora_load_plan(adapter_path: str, weight: float = 0.8) -> dict:
    """Piano caricamento adapter LoRA fine-tuned in diffusers."""
    p = Path(adapter_path).expanduser()
    return {"ok": p.exists(), "adapter": str(p),
            "weight": max(0.0, min(2.0, float(weight))),
            "diffusers_calls": [
                f"pipe.load_lora_weights({str(p)!r})",
                f"pipe.set_adapters(['default'], adapter_weights=[{weight}])"],
            "note": "adapter locale; verifica licenza base/dataset"}


def gallery_index(output_dir: str | None = None) -> dict:
    """Indice immagini generate (nome, dimensione, hash breve)."""
    base = Path(output_dir or ImageGenConfig().output_dir).expanduser()
    items = []
    if base.is_dir():
        for p in sorted(base.glob("*.png")):
            items.append({"name": p.name, "path": str(p),
                          "bytes": p.stat().st_size})
    return {"ok": True, "dir": str(base), "count": len(items),
            "images": items}
