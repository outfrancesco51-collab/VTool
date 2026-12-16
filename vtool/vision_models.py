"""Catalogo vision model open-weight / abliterated per frame search.

Scelta verificata sul web (dicembre 2026): per 8 GB VRAM il miglior
compromesso qualita'/memoria e' Qwen3-VL-8B-Instruct abliterated in
GGUF Q4_K_M (~5.0 GB file, ~6.7 GB a contesto 8K); Q5_K_M (~7.6 GB)
entra ma e' stretto. VTool NON scarica nulla da solo: espone catalogo,
piano memoria e comandi Ollama/llama.cpp; l'utente scarica e avvia il
server locale, poi VTool lo usa via VTOOL_VISION_SERVER (OpenAI-compat)
oppure via transformers con VTOOL_VISION_MODEL.

Privacy: il modello descrive oggetti/scena/testo visibile. Mai
riconoscimento facciale, mai identita' di persone.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict

@dataclass(frozen=True)
class VisionModelSpec:
    key: str; repo: str; params_b: float; quant: str
    file_gb: float; vram_gb_8k: float; license: str
    abliterated: bool; note: str
    def to_dict(self): return asdict(self)

CATALOG = (
 VisionModelSpec("qwen3-vl-8b-abliterated-v2-q4km",
  "mradermacher/Qwen3-VL-8B-Instruct-abliterated-v2-GGUF",8.19,"Q4_K_M",
  5.0,6.7,"Apache-2.0",True,"Consigliato 8GB VRAM: margine per KV cache/frame."),
 VisionModelSpec("qwen3-vl-8b-abliterated-v2-q5km",
  "mradermacher/Qwen3-VL-8B-Instruct-abliterated-v2-GGUF",8.19,"Q5_K_M",
  5.9,7.6,"Apache-2.0",True,"Qualita' superiore, stretto su 8GB: contesto <=8K."),
 VisionModelSpec("qwen3-vl-8b-abliterated-q4km",
  "mradermacher/Qwen3-VL-8B-Instruct-abliterated-GGUF",8.1,"Q4_K_M",
  5.03,6.8,"Apache-2.0",True,"v1 stabile, alternativa alla v2."),
 VisionModelSpec("qwen3-vl-4b-abliterated",
  "wangkanai/qwen3-vl-4b-instruct",4.0,"Q4_K_M",2.6,3.8,
  "Apache-2.0",True,"Fallback leggero smartphone/PC poca RAM (stima)."),
 VisionModelSpec("qwen2.5-vl-7b-abliterated",
  "huihui-ai/Qwen2.5-VL-7B-Instruct-abliterated",7.0,"Q4_K_M",4.7,6.2,
  "Apache-2.0",True,"Generazione precedente: fallback maturo."),
 VisionModelSpec("qwen3-vl-8b-instruct-official",
  "Qwen/Qwen3-VL-8B-Instruct",8.0,"BF16/GGUF",5.0,6.7,
  "Apache-2.0",False,"Ufficiale non abliterated, transformers/Unsloth."),
)
RECOMMENDED = CATALOG[0]

def recommend(vram_gb: float = 8.0, prefer_quality: bool = False) -> dict:
    fits=[m for m in CATALOG if m.vram_gb_8k <= max(1.0,vram_gb-0.4)]
    if not fits: fits=[CATALOG[3]]
    pick = fits[1] if (prefer_quality and len(fits)>1 and vram_gb>=8) else fits[0]
    if vram_gb < 5: pick = CATALOG[3]
    return {"vram_gb":vram_gb,"recommended":pick.to_dict(),
      "context_tokens":8192 if vram_gb>=8 else 4096,
      "headroom_gb":round(vram_gb-pick.vram_gb_8k,2),
      "confidence_note":"Memoria stimata a contesto 8K; risultati reverse-search con confidenza calibrata, mai 100%.",
      "privacy":"Oggetti/scena/testo soltanto; nessun riconoscimento facciale."}

def launch_commands(spec: VisionModelSpec = RECOMMENDED) -> dict:
    return {
     "ollama": f"ollama run hf.co/{spec.repo}:{spec.quant}",
     "llama_cpp": f"llama-server -hf {spec.repo}:{spec.quant} --mmproj-auto -c 8192 --host 127.0.0.1 --port 8080",
     "hf_url": f"https://huggingface.co/{spec.repo}",
     "mmproj": "Scarica anche mmproj-Q8_0 (~0.9GB): senza projector la visione non parte in llama.cpp.",
     "env": {"VTOOL_VISION_SERVER":"http://127.0.0.1:8080/v1",
             "VTOOL_VISION_MODEL":spec.repo},
     "note":"Download/avvio solo su azione esplicita dell'utente."}

def catalog_dict(vram_gb: float = 8.0) -> dict:
    return {"comparison":compare_qwen3_vs_25(),"models":[m.to_dict() for m in CATALOG],
            "plan":recommend(vram_gb),"launch":launch_commands()}
__all__=["CATALOG","RECOMMENDED","VisionModelSpec","recommend","launch_commands","catalog_dict"]

def compare_qwen3_vs_25():
    return {"winner":"Qwen3-VL","why":[
      "Contesto nativo 256K e video lungo con timestamp testuali precisi",
      "OCR multilingue molto piu' ampio (32 lingue) e grounding normalizzato",
      "DeepStack + interleaved MRoPE: dettaglio fine e temporalita' migliori"],
     "qwen2_5_vl":"Matura e leggera, ma OCR/video/grounding inferiori.",
     "recommendation":"Qwen3-VL-8B abliterated v2 Q4_K_M su 8GB VRAM."}
