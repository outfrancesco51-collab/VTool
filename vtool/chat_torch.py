"""Router intenti chatbot locale PyTorch (fallback NumPy), originale.

NON è un LLM: è un classificatore leggero bag-of-words che instrada il
messaggio (ricerca / musica / party / compositing / download / settings /
chat) prima di chiamare il modello locale scelto dall'utente (Qwen via
Ollama/Unsloth/llama.cpp, vedi local_llm.py). Training su frasi sintetiche
IT/EN generate da template: accuratezza riportata onestamente, nessun
dato personale, nessuna identificazione di persone.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

INTENTS = ["search", "music_identify", "music_reco", "party", "composite",
           "download", "settings", "hardware", "chat"]
_TEMPLATES = {
    "search": ["cerca {x}", "trova video di {x}", "search {x} videos",
               "voglio guardare {x}", "find {x} online", "ricerca {x}"],
    "music_identify": ["che brano è {x}", "non riesco ad ascoltare {x}",
                       "che canzone è questa foto", "identify this song {x}",
                       "trova il brano dalla cover", "what song is this"],
    "music_reco": ["consigliami musica {x}", "playlist {x}",
                   "recommend songs {x}", "brani simili a {x}",
                   "musica per allenarmi", "suggest music {x}"],
    "party": ["crea un party", "entra nel party con codice {x}",
              "party vocale con amici", "start a watch party",
              "join party code {x}", "chat vocale insieme"],
    "composite": ["monta il video con nodi", "effetto bloom sul layer",
                  "keyframe opacità timeline", "compositing after effects",
                  "maschera e blend mode", "renderizza il frame {x}"],
    "download": ["scarica questo video {x}", "download {x} in mp4",
                 "salva offline {x}", "scarica audio mp3 {x}"],
    "settings": ["apri le impostazioni", "cambia tema {x}",
                 "settings audio fx", "imposta riverbero", "tema scuro"],
    "hardware": ["ottimizza qwen su 6gb vram", "quanta ram serve {x}",
                 "quantizzazione gguf o awq", "profilo 16gb ram",
                 "gpu layers llama.cpp", "auto tune modello locale"],
    "chat": ["ciao come stai", "spiegami {x}", "che ne pensi di {x}",
             "hello there", "raccontami una storia", "grazie mille"],
}
_FILLERS = ["gattini", "phonk", "napoli", "gameplay", "lofi", "conan",
            "italia", "anime", "jazz", "rock", "documentario", "sport"]


def synthetic_dataset(repeats: int = 40) -> list[tuple[str, str]]:
    rows = []
    for intent, templates in _TEMPLATES.items():
        for i in range(repeats):
            for tpl in templates:
                rows.append((tpl.format(x=_FILLERS[i % len(_FILLERS)]), intent))
    return rows


def _features(text: str, dim: int = 1024):
    import numpy as np
    vec = np.zeros(dim, dtype="float32")
    toks = re.findall(r"[a-zà-ù0-9']+", (text or "").lower())
    grams = toks + [f"{a} {b}" for a, b in zip(toks, toks[1:])]
    for tok in grams:
        vec[int(hashlib.md5(tok.encode()).hexdigest(), 16) % dim] += 1.0
    norm = float((vec ** 2).sum() ** 0.5) or 1.0
    return vec / norm


def train_router(out_dir: str | Path, epochs: int = 60) -> dict:
    """Addestra router; .pt se PyTorch c'è, altrimenti .npz NumPy."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = synthetic_dataset()
    import random
    random.Random(7).shuffle(rows)  # split stratificato circa, non per blocchi
    split = int(len(rows) * 0.85)
    train, val = rows[:split], rows[split:]
    try:
        import torch
        from torch import nn
        torch.manual_seed(7)
        x = torch.tensor([_features(t) for t, _ in train])
        y = torch.tensor([INTENTS.index(i) for _, i in train])
        xv = torch.tensor([_features(t) for t, _ in val])
        yv = torch.tensor([INTENTS.index(i) for _, i in val])
        model = nn.Sequential(nn.Linear(1024, 128), nn.GELU(),
                              nn.Dropout(0.1), nn.Linear(128, len(INTENTS)))
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3,
                                weight_decay=1e-4)
        loss_fn = nn.CrossEntropyLoss()
        for _ in range(epochs):
            model.train()
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            acc = float((model(xv).argmax(1) == yv).float().mean())
        path = out / "chat_router.pt"
        torch.save({"state_dict": model.state_dict(), "intents": INTENTS,
                    "dim": 1024, "val_accuracy_synthetic": acc}, path)
        return {"backend": "pytorch", "path": str(path),
                "val_accuracy_synthetic": round(acc, 4),
                "samples": len(rows),
                "note": "Router intenti su frasi sintetiche, non un LLM."}
    except ImportError:
        import numpy as np
        rng = np.random.default_rng(7)
        x = np.stack([_features(t) for t, _ in train])
        y = np.array([INTENTS.index(i) for _, i in train])
        xv = np.stack([_features(t) for t, _ in val])
        yv = np.array([INTENTS.index(i) for _, i in val])
        w = rng.normal(0, 0.05, (1024, len(INTENTS))).astype("float32")
        b = np.zeros(len(INTENTS), dtype="float32")
        onehot = np.eye(len(INTENTS), dtype="float32")[y]
        for _ in range(epochs * 12):
            logits = x @ w + b
            probs = np.exp(logits - logits.max(1, keepdims=True))
            probs /= probs.sum(1, keepdims=True)
            grad = (probs - onehot) / len(x)
            w -= 1.2 * (x.T @ grad + 1e-4 * w)
            b -= 1.2 * grad.sum(0)
        acc = float(((xv @ w + b).argmax(1) == yv).mean())
        path = out / "chat_router.npz"
        np.savez(path, w=w, b=b, intents=np.array(INTENTS))
        return {"backend": "numpy-fallback", "path": str(path),
                "val_accuracy_synthetic": round(acc, 4),
                "samples": len(rows),
                "note": "PyTorch assente: fallback NumPy, stesso router intenti, non un LLM."}


_RULES = [
    ("music_identify", r"che (brano|canzone)|non riesco ad ascoltare|identify.*song|dalla (foto|cover)"),
    ("party", r"party|codice.*entr|watch together|vocale insieme"),
    ("composite", r"composit|keyframe|bloom|layer|maschera|timeline|monta"),
    ("download", r"scarica|download|salva offline"),
    ("settings", r"impostazion|settings|tema|riverbero|equalizz"),
    ("hardware", r"vram|gguf|awq|quantizz|ram serve|gpu layers|ottimizza.*(qwen|modello)"),
    ("music_reco", r"consigliami musica|playlist|recommend.*song|brani simili|musica per"),
    ("search", r"cerca|trova video|search|voglio guardare|find .*video"),
]


def predict_intent(text: str, model_path: str | Path | None = None) -> dict:
    """Regole trasparenti prima; modello locale se fornito e leggibile."""
    low = (text or "").lower()
    for intent, pattern in _RULES:
        if re.search(pattern, low):
            return {"intent": intent, "confidence": 0.92,
                    "source": "rules", "route": _route(intent)}
    if model_path and Path(model_path).suffix == ".npz" and Path(model_path).exists():
        try:
            import numpy as np
            data = np.load(model_path, allow_pickle=False)
            logits = _features(text) @ data["w"] + data["b"]
            probs = np.exp(logits - logits.max())
            probs /= probs.sum()
            idx = int(probs.argmax())
            intent = str(data["intents"][idx])
            return {"intent": intent, "confidence": round(float(probs[idx]), 3),
                    "source": "numpy-router", "route": _route(intent)}
        except Exception:
            pass
    return {"intent": "chat", "confidence": 0.5, "source": "default",
            "route": _route("chat")}


def _route(intent: str) -> str:
    return {"search": "/api/search/expanded",
            "music_identify": "/api/music/identify",
            "music_reco": "/api/music/recommend",
            "party": "/api/party/create",
            "composite": "rust/vtool-composite + UI Compositing",
            "download": "download con diritti confermati",
            "settings": "/api/settings/extended",
            "hardware": "/api/hardware/profiles",
            "chat": "modello locale utente (Ollama/Unsloth)"}[intent]


if __name__ == "__main__":
    import sys
    print(json.dumps(train_router(sys.argv[1] if len(sys.argv) > 1
                                  else "vtool/data"), indent=2))
